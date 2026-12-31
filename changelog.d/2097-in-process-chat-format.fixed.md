- **A model run inside Maxim's own process is prompted in its own chat format** (#2097): Maxim used the format its
  profile named and never checked it against the model file. A file whose chat template is another format is now prompted
  in that format, with a warning. DeepSeek-R1-Distill-Qwen, which a profile often calls ChatML, is one. When the two
  agree, the prompt is the same as before.
  - **A model with no format is refused:** when the file has no chat template and no `prompt_style` is set, the call stops
    and says how to set one. It used to get the Mistral format.
  - `MAXIM_LLM_PROMPT_STYLE` still overrides the file, now with a warning when they differ.
  - Llama 2 and Llama 3 prompts could start with two start tokens, which lowers reply quality. They now start with one.
  - A simulation report names the format that was really used.
