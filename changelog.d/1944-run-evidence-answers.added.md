- **A sim report's run evidence now counts operator text and prompt answers** (#1944, PR B3): the sealed
  `report.provenance["run_evidence"]` stamps `operator_injections`. It counts every line the operator's stdin reader
  takes (commands included), every answer delivered to the AUT's prompt, and every line the run's own
  `request_interaction` read from stdin.
  - Prompt handlers report where an answer came from (`PromptResponse.answer_source`: `stdin`, `default` or
    `unknown`, which is the default). The source is read from the raw line, so an empty line counts as read and only
    end of input counts as `default`. Only the built-in handler the run built, still as it was built, is believed.
    Each answer from a caller's `prompt_handler` (or a handler someone replaced) counts in `unverified_requests`.
  - The non-interactive default (what `--interactive false` answers) is the sim's own answer and is not counted.
  - Anything counted after the seal stamps `sealed` false and every count null.
- **Changed: piped operator text in a sim binds UNKNOWN, not SIM** (#1944, PR B3; owner decision 2026-12-15). This
  covers a `USER GUIDANCE` line, a `/new` goal or free text read from a stdin that is not a terminal, and a DM
  player's answer read that way. Such text is neither the sim's nor a verified person's, so actions it triggers are
  voice-gated, and a piped "yes" no longer counts as the sim's own answer. Text typed at a terminal is unchanged.
