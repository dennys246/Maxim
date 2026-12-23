- **The bare-LLM floor's shared pieces** (#1352, B2 PR 1): the router's tool path takes a caller's own system prompt
  (`generate_json(tool_system=...)`, no planning-mode swap, a `ValueError` with any other prompt; every Maxim caller
  is unchanged), its request-context normaliser and prompt-segment delimiter live in `models/language/` (old names
  re-export), `maxim.time`'s package init re-exports `SCN`, `TemporalSignature`, `circular_distance`,
  `OscillatorNetwork` and `OscillatorConfig` lazily (`from maxim.time import SCN` still works; importing
  `maxim.time.agent_time` no longer loads the SCN), and the turn policy the agent and
  the floor arm share moves into a new bio-free `src/maxim/turn/` package (the planning-retry corrections included,
  text unchanged). The architecture audit gains one canonical
  bio list (`utils/audit.py::BIO_LAYERS`), dotted-module entries, a `may_import` exception list and a per-name
  reading of a package's lazy re-export table (`from maxim.time import SCN` is judged as `maxim.time.scn`), with rules for
  `turn/` and `baselines/`.
