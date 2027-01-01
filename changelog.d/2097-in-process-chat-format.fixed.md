- **A model run inside Maxim's own process is prompted in its own chat format** (#2097): Maxim used the format its
  profile named and never checked it against the model file. A file whose chat template is another format is now prompted
  in that format, with a warning. DeepSeek-R1-Distill-Qwen, which a profile often calls ChatML, is one. When the two
  agree, the prompt is the same as before.
  - **A model with no format is refused:** when the file has no chat template and no `prompt_style` is set, the run
    stops and says how to set one. It used to get the Mistral format. `LLMAgent.generate` raises `ChatFormatRefused`.
  - A provider entry with its own model no longer borrows the session's `prompt_style`, such as one set at the top of
    llm.json. If that model's file has no chat template, set `prompt_style` on the entry itself.
  - `MAXIM_LLM_PROMPT_STYLE` still overrides the file, now with a warning when they differ. `LLMAgent` reads it too.
  - Phi-4 is no longer taken for ChatML, in Maxim's own process or on a server it starts.
  - Llama 2 and Llama 3 prompts could start with two start tokens, which lowers reply quality. They now start with one.
  - `LLMAgent.switch_model` no longer hangs forever.
  - A simulation report names the format that was really used.
