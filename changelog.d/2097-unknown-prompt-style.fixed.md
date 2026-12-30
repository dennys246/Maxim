- **An unknown prompt style stops the run instead of silently using the Mistral format** (#2097): a name Maxim doesn't
  know in `MAXIM_LLM_PROMPT_STYLE` or llm.json is refused at startup with the valid names, and `maxim doctor` reports it.
  A blank `MAXIM_LLM_PROMPT_STYLE` now leaves the model profile's own style in place; it used to select Mistral's.
