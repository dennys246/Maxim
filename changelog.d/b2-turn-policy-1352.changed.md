- **The bare-LLM floor's shared pieces** (#1352, B2 PR 1): the router's tool path takes a caller's own system prompt
  (`generate_json(tool_system=...)`, no planning-mode swap; every Maxim caller is unchanged), its request-context
  normaliser and prompt-segment delimiter live in `models/language/` (old names re-export), `maxim.time` loads lazily,
  and the turn policy the agent and the floor arm share moves into a new bio-free `src/maxim/turn/` package. The
  architecture audit gains one canonical bio list (`utils/audit.py::BIO_LAYERS`), dotted-module entries and a
  `may_import` exception list, with rules for `turn/` and `baselines/`.
