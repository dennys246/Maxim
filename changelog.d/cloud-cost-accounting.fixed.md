- **An empty reply no longer makes a second, unbilled call** (#2052). When a structured backend (the OpenAI,
  Anthropic or peer backend) answered nothing, the router re-sent the user turn alone through `backend.complete`: a
  second full call, retries and all, with no system prompt, no budget-tier model and no tools. An answer from it
  reached the caller unbilled and unaudited. Every cloud failure triggered it, since the cloud backends report a
  failure as an empty reply. The empty reply is now the attempt's outcome: the provider cools down as for any failed
  attempt, and the dispatch moves on to the next provider. On a setup with a single provider, a model that answers
  nothing (a reasoning model out of tokens, for one) now shows as unavailable instead of being masked by an answer
  made without its system prompt. A reply with no text that the provider still charged for (thinking used up
  `max_tokens`, several tool calls and no text, a refusal) is now billed and audited. Its cost counts in report.json's
  `cost_usd` but not in its token totals, which only see replies with text.
- **Claude spend is counted in full** (#2053). Anthropic reports uncached input, cache reads and cache writes as
  three separate counts. The backend read the uncached count as the total, so it subtracted the cache reads a second
  time and never billed cache writes. Since prompt caching is on in every Anthropic profile, the cost ledger
  under-counted Claude calls and the router's cost ceilings (`max_session_cost`, the hourly, daily and monthly caps)
  were enforced against the low number.
  - `LLMResponse.input_tokens` is now the full prompt for Claude, as documented. Claude token totals (report.json's
    `total_input_tokens`, energy accounting, the cloud audit) now include cache reads and writes, so counts from
    before and after this change are not comparable.
  - The new field `LLMResponse.cache_write_input_tokens` carries the writes. `ModelPricing` gains an optional
    `cache_write_price` (default: the input price), and `pricing` entries in `llm.json` may set it.
  - The built-in Claude prices are corrected: Haiku 4.5 was billed at $0.80/$4 per 1M tokens (it is $1/$5) and
    Opus 4.6 at $15/$75 (it is $5/$25). Cache writes are priced at 1.25× input.
