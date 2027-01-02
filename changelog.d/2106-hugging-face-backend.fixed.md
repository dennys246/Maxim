- **A Hugging Face model is prompted in its own chat format** (#2106): Maxim used the format its profile named and never
  read the chat template that comes with the model's tokenizer. It now follows the same rules as a model file (#2097): a
  template in another format is used, with a warning, and `MAXIM_LLM_PROMPT_STYLE` still overrides it. When the two
  agree, the prompt is the same as before.
  - A model with no chat template and no `prompt_style` is refused, with how to set one.
  - A prompt no longer starts with two start tokens.
- **A Hugging Face model's reply no longer stops after one token** (#2106): the check for stop words also read the end of
  the prompt, which holds one in the ChatML, Llama 3, Phi-3 and Gemma formats.
- **A prompt that is too long for a Hugging Face model is refused instead of cut** (#2106): it used to lose its end, the
  question itself, without a warning. The next provider is tried if there is one. The limit is the smaller of `n_ctx`
  and the model's own window, where its config gives one. A prompt that leaves only a little room now gets a
  shorter reply.
- **A call made while a Hugging Face model loads now waits for it** (#2106): it used to get an empty reply, and the
  router then skipped the model for a while. A model that fails to load is now reported as not ready, and a missing
  package is named on every call, not only the first.
