- **An unknown prompt style stops the run instead of silently using the Mistral format** (#2097): a name Maxim doesn't
  know in `MAXIM_LLM_PROMPT_STYLE` or llm.json is refused at startup with the valid names, and `maxim doctor` reports it.
  Every entry in llm.json is checked, including unused profiles and cloud providers.
- **A blank model setting no longer selects the default Mistral model** (#2097): a blank `MAXIM_LLM_PROMPT_STYLE`,
  `MAXIM_LLM_MODEL`, `MAXIM_LLM_MODEL_BASE`, `MAXIM_LLM_MODEL_PATH` or `MAXIM_LLM_QUANTIZATION`, or a blank or null value
  in llm.json, now leaves the model profile's own value in place. An unknown quantization is still replaced by the
  default, now with a warning.
