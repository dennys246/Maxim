- **The orchestrator's stall nudge reads what the agent said, not its tool's name** (#1288): its "You have spoken"
  example is chosen by the last action's `ActionRecord.utterance` (the words a speech tool delivered, by its declared
  `Tool.speech_params`), so `speak` and any body's speech affordance count, and a speech call that failed and
  delivered nothing does not.
