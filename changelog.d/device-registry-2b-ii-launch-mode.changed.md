- **robots.yaml: an entry's `launch.mode` must now be an embodied run mode** (`exploration`, `live`, `sleep`, `train`
  or `reflection`; #1806 PR 2b-ii). A hand-written `launch: {mode: agentic}`, or any other value, used to load
  unchecked. It now fails the robots.yaml load, for every robot run and for `maxim device list`, with an error that
  names the entry and the allowed modes. No shipped writer produced one.
