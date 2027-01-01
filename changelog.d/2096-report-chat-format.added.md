- **A simulation report now says which chat format each model was prompted in** (#2096). Every model entry names the
  format and where it came from: the model file, the profile, Maxim's default, or unknown when Maxim did not start the
  server. A run that prompts one model in two formats no longer counts as one established model. The report's
  `provenance_schema` is now 6.
