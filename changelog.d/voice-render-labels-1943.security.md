- **Voice and unverified text is labelled in the request and in the current-turn prompt lines, not only in a live voice
  User Request** (#1943, part 1 of 2): the label is now chosen from who the words came from (the input's bound origin),
  never from the "CLI"/"voice" channel string, which also carried transcript-merged and unknown-origin text.
  - The User Request section (including the wake-word fallback that stands in for it) and a tool follow-up's request
    take a long label on their own line above the request: the voice one as before, and a new one for text nobody can
    attribute. The follow-up's request moves out of its
    loose `Original request: "…"` line into its own `=== Original Request ===` section, rendered like the User Request
    (line breaks kept, frame markers defanged as before, and every line neutralized, the first and last included, so
    a header line in the request cannot end or forge the section).
  - List-like lines take a short inline tag, `[voice, unverified]` or `[source unverified]`, and are rendered as ONE
    line (`utils/prompt_text.py::sourced_line`), so line breaks, quotes, a fake `User:` line, a header or a tag inside
    the words stay inside the quoted line: the current percept's `User input:` / `Heard:` lines, Recent Speech, a
    requested change and ExecAgent's lists.
  - A tool follow-up now reaches the prompt as structured data on the request (`LLMRequest.followup`), not as text
    the prompt builder looks for by a `[ACTION_FOLLOWUP` prefix. The unused `[SEARCH RESULT` reader is removed, so an
    outside line with either prefix is never taken for a follow-up, and an observation text starting
    `[ACTION_FOLLOWUP` now counts as unverified rather than as the agent's own output.
  - Working memory treats `cli` text as the operator's only when its origin is the operator or a clean sim's
    narrator; voice-merged and unknown text there is framed as external.
  - State restored with `RuntimeState.load_json` no longer brings back a waiting input, the operator slot, the
    loop's own reply or a requested change's origin.
  - Not yet labelled (#1943 part 2): inputs held while a submit is in flight, the deferred `=== New Instructions ===`,
    conversation history and summaries.
- **Sims and experiment prompts change** (owner decision Q4, 2026-12-09): a non-clean `--sim` scenario line or game
  chat line has no known origin, so the prompt lines above carry `[source unverified]` for it and working memory frames
  it as external. A clean sim's typed narrator line is unchanged, but its `transcript` percepts are room-mic text
  (they bind VOICE), so their `Heard:` / `User input:` lines and the User Request now carry the voice tag or label.
  Prompts under the experiment baselines (BF2) shift for non-clean runs and for any run with a transcript.
