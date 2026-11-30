- **Strict cloud redaction now covers every private section of the standalone exec prompt** (#1752; a residual
  of GHSA-8r36-g3rm-mf85 / GHSA-7xgg-5cm6-g46f). The standalone `ExecAgent` prompt's (unused by Maxim's own entry points, but a
  pymaxim user's `MaximAgent.on_start()` reaches it with a cloud-capable router) `RECENT SPEECH:`,
  `COMMS MESSAGES (SMS/Voice):` and `RECENT OUTCOMES:` sections had no redaction rule, so `strict` sent them to a
  cloud model whole. They are now classified as the main prompt's speech, inbound-message and tool-output
  sections are. Every body the prompt interpolates is now neutralized: speech, CLI inputs, comms and outcomes,
  then the memories with everything after them (causal predictions, learned associations, the bio enrichment,
  working notes, the workspace listing, statistics, the Default Network and the budget). A line that reads as a
  section boundary can therefore no longer end a redacted section early.
