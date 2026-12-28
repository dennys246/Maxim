- **The safety review of code is never sent to a cloud model.** The review prompt holds the code whole, and it was sent
  to whichever model the run used, under every redaction policy. It now goes to a self-hosted model only: an in-process
  model, a Maxim peer, or a server flagged `allow_local_endpoints` whose URL can only reach a private network: no proxy
  carries it, and an `https://` address is a private IP address or `localhost`. A server set as a lane's remote URL
  counts as your own peer, so do not put a cloud vendor's address there. An `http://` peer that a proxy carries does not
  count unless `NO_PROXY` lists its host. With none, the built-in patterns decide alone, so a run that uses only cloud
  models no longer gets a model's review.
- **The names of the objects the camera sees are private.** `=== Current Observation ===` and the results of
  `focus_interests`, `novelty_track` and `scene_summary` are withheld from cloud models under `standard` and `strict`;
  `relaxed` sends them. The three tools' log lines no longer name them.
- **Remembered text no longer reaches a cloud model through a tool whose result is otherwise open.** `examine`,
  `observe_actions` and the end-of-simulation report could repeat a file, a memory or a message. Only that part is now
  withheld, by its own class: the present scene, the other actions and what the agent said are still sent, also when a
  part may repeat a command's output. `sense_tools`, the replanning prompt and the reflection on a failed tool follow
  the same rule. `explain` is private as a whole. In a follow-up these parts come after the rest of the result;
  self-hosted models still see them, and the length limit does not count their markers.
- A blocked cost budget no longer drops an OpenAI-compatible server flagged `allow_local_endpoints` from the local
  fallback.
