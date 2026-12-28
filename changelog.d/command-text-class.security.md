- **A command's output is withheld from cloud models wherever it is repeated.** The result of a command tool was already
  never sent to a cloud model. Short previews of it in the history sections, and copies read back from memory, learned
  predictions, reflections and summaries, were sent under the `relaxed` policy. They are now withheld under every
  policy. Text whose tool is no longer known, such as history restored from disk, is withheld too. Under `relaxed`,
  short previews of results from tools that read stored text back are therefore withheld as well, and so are previews
  recorded under a name such a tool also answers to (`web_search`, `internet_search`, `look`, `inspect`, `research`).
  Self-hosted models are still sent it, within the same length limits as before. Not detected: a model's own rewording
  of a command's output, and a command's output that was saved to a file and read back.
- **A simulation campaign no longer sends a tool's raw result to a model to work out what the player chose.** When the
  player acted without speaking, the whole result was put in that prompt, under every policy. The model now sees only
  the player's words and the names of the tools called.
- `explain` could repeat a learned link that held a command's output, and is now withheld when it does. A simulation's
  log line for a result that repeats a command's output shows only its length and a digest.
