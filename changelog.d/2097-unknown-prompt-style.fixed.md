- **An unknown prompt style stops the run instead of silently using the Mistral format** (#2097): a name Maxim doesn't
  know in `MAXIM_LLM_PROMPT_STYLE` or llm.json is refused at startup with the valid names, and `maxim doctor` reports it.
  Every entry in llm.json is checked, including unused profiles and cloud providers.
- **A blank model setting no longer replaces the profile's own value** (#2097): a blank `MAXIM_LLM_PROMPT_STYLE`,
  `MAXIM_LLM_MODEL`, `MAXIM_LLM_MODEL_BASE`, `MAXIM_LLM_MODEL_PATH` or `MAXIM_LLM_QUANTIZATION`, or a blank, null or
  false value for one of them in llm.json, is now ignored. Several of them used to select the default Mistral model, file
  or format. A `prompt_style` of false is refused as an unknown name. An unknown quantization is still replaced by the
  default, now with a warning. A blank `n_ctx`, `stop` or other model number is ignored the same way: a blank
  `MAXIM_LLM_N_CTX` used to give every model a 16384 context.
- **A local fallback placement never runs the session's model in place of its own** (#2097 review): it did so on the
  transformers backend, and on llama.cpp when the fallback's file was missing. A missing file is now asked for, or
  refused, under the fallback's own name. A fallback also uses its own quantization and stop tokens, not the session's.
