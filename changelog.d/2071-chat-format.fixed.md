- **A local model server uses the model's own chat format** (#2071): Maxim started every local server with ChatML
  markers, so Mistral, Llama, Gemma and Phi models got prompts in a format they were not trained on. The server now uses
  the chat template stored in the model file, and a template that refuses or drops a system message gets it at the start
  of the first user message. A model file with no usable template is not served: at startup Maxim warns and runs the
  model in process, and `maxim peer llm` refuses the swap while the old model keeps serving. Qwen and other ChatML
  models start exactly as before. A server left running by an older Maxim keeps ChatML until it is restarted.
