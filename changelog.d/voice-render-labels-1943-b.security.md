- **Held inputs, conversation history and the context pool are labelled by who said them** (#1943, part 2 of 2;
  completes it with part 1).
  - **Held inputs:** the inputs a follow-up or a re-plan carries (`=== New Instructions ===`) travel with their own
    origin from where they were heard to the request. Each renders as ONE quoted line, tagged `[voice, unverified]` or
    `[source unverified]` like the other list lines, so a line break or a header inside one cannot start another item.
    The request's composite origin now counts each held input's real origin instead of an UNKNOWN placeholder, so
    typed-only held inputs no longer make a request unverified.
  - **Conversation history:** each `User:` / `Maxim:` line is ONE quoted line, the user's tagged by who said it (the
    model's own reply is collapsed to its line too, so it cannot be talked into forging a `User:` turn).
  - **Context pool ("Recent Observations"):** every entry is rendered when the prompt is built, from the raw words,
    never from the stored line: a percept's `Heard:` and `User input:` and a conversation entry are tagged, an
    `add_raw` entry is `[source unverified]`, and a tool outcome's result is framed as data on its own line with a
    fresh nonce (it was shown raw), external for a tool whose output is untrusted. A summary line carries
    `[summary, may include unverified speech]`, and the summarizer is given the tagged lines.
  - **Restored context pool:** nothing on disk can claim an origin. Every entry and turn read back from a saved
    context pool renders as one line tagged `[restored, unverified]`, whatever the file claims, and an origin is never
    written to the file. Restored summaries under "Historical Context" are
    tagged restored too.
  - **Context pool entries an embedder builds** without a known kind render `[source unverified]`, as `add_raw` does.
  - `get_context_text(max_tokens=…)` keeps the newest whole lines that fit, never a cut through a line, and is no
    longer cached (an outcome's frame takes a fresh nonce on every read).
