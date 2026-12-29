- **A local model server uses the model's own chat format** (#2071): Maxim started every local server with ChatML
  markers, so Mistral, Llama, Gemma and Phi models got prompts in a format they were not trained on. The server now uses
  the chat template stored in the model file, and a template that can't take a system message gets it at the start of the
  first user message. Qwen and other ChatML models start exactly as before; a model a profile wrongly calls ChatML, such
  as DeepSeek-R1-Distill-Qwen, now gets its own format.
  - **Models that stop being served:** a file with no chat template, which common phi-2 and Llama 2 files are. At startup
    Maxim warns and runs the model in its own process; a leader's peers get no model until it restarts with another one,
    and server mode reports NOT READY. `maxim peer llm` refuses such a model and keeps the old one serving.
  - **Other OpenAI clients of a leader:** Mistral and Gemma formats refuse turns out of order or a second system message,
    which ChatML accepted.
  - A server left running by an older Maxim keeps ChatML until it is restarted; Maxim now warns when it reuses one.
  - The local LLM extras need `jinja2>=3.1.6`, since a model file's template runs in its sandbox.
