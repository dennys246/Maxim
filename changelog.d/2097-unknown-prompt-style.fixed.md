- **An unknown prompt style stops the run instead of silently using the Mistral format** (#2097): a name Maxim doesn't
  know in `MAXIM_LLM_PROMPT_STYLE` or llm.json is refused at startup with the valid names, and `maxim doctor` reports it.
  Every entry in llm.json is checked, including unused profiles and cloud providers.
- **A blank model setting no longer replaces the profile's own value** (#2097): a blank `MAXIM_LLM_PROMPT_STYLE`,
  `MAXIM_LLM_MODEL`, `MAXIM_LLM_MODEL_BASE`, `MAXIM_LLM_MODEL_PATH` or `MAXIM_LLM_QUANTIZATION`, or a blank or null value
  in llm.json, is now ignored. Several of them used to select the default Mistral model, file or format. An unknown quantization is still replaced by the
  default, now with a warning.
- **A model file with no prompt style set is now warned about** (#2097): when Maxim runs a model in its own process and
  nothing sets that model's `prompt_style`, it still uses the default format, and now says so once.
