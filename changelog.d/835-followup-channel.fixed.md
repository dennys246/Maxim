- **A tool's result no longer reaches the model as something a person said** (#835): the agent loop used to append each
  tool follow-up to `context.cli_inputs` as a synthetic `[ACTION_FOLLOWUP …]` line, so the exec agent's percept, the
  fallback and sleep wake-word scans and the prompt's input window read tool output as user input (a fetched page
  containing a wake word could wake a sleeping agent), and a person's own line starting `[ACTION_FOLLOWUP` was not
  treated as input. The follow-up now rides the request typed: `LLMRequest.followup` when the request answers it, and
  the new `LLMRequest.accompanying_followup` when it arrived in the same tick as a new input. `cli_inputs` hold only what
  arrived on an input channel.
- **A tool result that arrives with a new input is shown, not dropped** (#1721): the new input's request carries it as
  a budgeted `=== Tool Result ===` section. A result the budget cannot fit, or a request with no tool prompt, logs its
  loss by tool and length. A follow-up still pending when a new input arrives through the tick's input channel is
  still cancelled, as before.
