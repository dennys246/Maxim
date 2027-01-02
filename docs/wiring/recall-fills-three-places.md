# Recall into the prompt: three places, filled by more than the ranker

**Established by:** the four-lens design review of the recall-against-floors skeleton, 2027-01-02
([../experiments/rationale/recall-floors/](../experiments/rationale/recall-floors/)); three lenses read the same
code independently. Nothing here was measured in a run.

**If you design an experiment on cross-session recall, expect this:**

- **The unit that reaches the prompt is "one of three places", not "the ranker's top hit".**
  `integration/bio_enrichment.py::BioEnrichmentPipeline._query_hippocampus_traced` tries a graph route (inert in
  production), then the cue route (`recall(query=<the whole input text>)`, ranked by
  `memory/hippocampus_retrieval.py::_rank_by_relevance`), and when fewer than three records surfaced it fills the
  rest from the goal route and then a substring search. So a cue that shares no key with its target does not
  return "nothing": it returns whatever those fills and newer records supply.
- **Every key in the cue counts, including template words.** A question template whose fixed words survive keying
  gives every earlier use of that template a non-zero score. Check templates with `memory/text.py::key_tokens`;
  some question words are stop words and some are not.
- **Recency breaks every tie, and session 2 keeps writing.** Each earlier probe and each of the agent's own
  records is newer than every carried fact, so it wins ties against them.
- **The store's load variable is the competitor count.** The store holds thousands of records and evicts nothing
  at experiment sizes. What limits recall is how many records tie or beat the target on the cue's keys, against
  three places.
- **A recalled record is cut at 240 characters of what was heard** (`utils/prompt_text.py::RECALLED_WORDS_MAX_CHARS`).
  One fact per line keeps the answer inside the cut.
- **"Surfaced" in the retrieval trace is not "in the prompt the model read".** The trace is written before the
  prompt budgeter's cuts.
- **A scripted sim ends its session lightweight** (`runtime/bio_integration.py::BioSession.resolved_consolidation`):
  the stores are saved, and no sleep, promotion or semantic consolidation runs. A console or chat session ends
  full. An arm on the scripted path is not "Maxim as installed" at that step.
- **On the Exp 63c runner the agent acted and did not speak.** Its committed run holds no spoken reply in 16
  turns. An experiment that scores answers needs a goal, a probe wording and a tool that make a reply the natural
  act, and a reply-rate check before anything else is read.

**Measure it like this:** replay the stimuli offline through the whole pipeline function, not the ranker alone;
report, per probe, stored → surfaced (and by which route) → rendered in the prompt as sent → answered.
