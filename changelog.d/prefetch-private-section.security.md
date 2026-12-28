- **Files read ahead for a typed request now follow the cloud redaction policy.** When a line typed at the terminal
  names a workspace file or a topic, Maxim reads the matching files before the model is asked. Their text went to a
  cloud model under every policy, the default included. It is now one private section, treated as a `read_file` result
  is: `standard` and `strict` withhold it, `relaxed` sends it. The hint to write without reading first is withheld with
  it. An action you asked to change is private in the same way, because its parameters can hold a whole file; your own
  request is still sent. Self-hosted models still see both. Blank lines in shown files are now marked, with a note that
  says so.
