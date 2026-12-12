- **Context prefetch reads working-directory files into the prompt only for a line a person typed at this machine**
  (Part of #1342, item 2): the speculative prefetcher (`runtime/prefetch.py`) used to run on every user input, so
  text nobody typed locally could pull files from the process's working directory into the model's context. That
  includes a wake-word voice transcript, an `api.run` goal, console Talk chat, a mailbox entry, a simulated or
  LLM-written turn, a scenario line and the loop's own replies. With a cloud model, those file contents then left
  the machine. Prefetch now runs only for a line typed at the local terminal: the embodied runtime's console reader,
  or the interactive chat (`maxim --sim ... --interactive true`) with a real TTY on stdin. Every other turn skips it
  and logs one `prefetch_skipped` event (verbosity 2). The gate has two layers: the loop must take the typed line
  itself (an in-process marker that no observation, saved state or other channel can set), and the stored input
  must be bound to the operator. `LoopController.run_prefetch` now takes a required keyword-only `local_cli: bool`.
  Item 1 of #1342 (`maxim.run()` writing under the working directory) is not changed here.
