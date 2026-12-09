- **Prompts and two tool results render time through the perceived-time port** (world clock A-pre PR 2, OD-A3).
  `LLMWorker`, `PromptBuilder`, `ContextPool`, `MemoryRecallTool` and `SceneSummaryTool` take a keyword-only `port=`
  (default: the host's local calendar, so robots and the CLI render every date and time exactly as before). Under
  `NO_CALENDAR` no datetime section, `CURRENT DATE` block, `[HH:MM:SS]` context stamp or raw epoch reaches the model,
  and ANSWER_ONLY's first block reads "No calendar date or time is available." `build_identity_section` drops its
  unused `date_str`/`time_str` parameters. The `internet_search` and `web_search` descriptions ask for the date given
  in the prompt, when there is one, instead of always "the CURRENT DATE", and their examples drop a fixed date. No
  production caller passes a non-default port yet, so the `NO_CALENDAR` behaviour is capability until OD-A10's
  embedded entry point supplies it.
