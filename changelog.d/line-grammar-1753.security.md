- **One prompt line grammar for untrusted-text framing and cloud redaction** (#1753): `content_safety` held two
  answers to "is this line a section boundary" (#1519's framing, #1739's redaction), which disagreed at the edges.
  Now one predicate, `is_prompt_boundary_line` (a `=== X ===` header, an all-caps `NAME:` line or a plain boundary
  line), one splitter and one break set serve the section renderer, frame quoting, frame pairing and cloud
  redaction; `is_section_header` and `is_section_boundary_line` are removed.
  - A headed section's body now quotes a whole-line `NAME:` with `| `, and frame pairing refuses a pair across a
    plain boundary line or across a `\n` line that is a boundary as a whole (a U+2028 inside a `=== X ===` line).
  - Cloud redaction no longer ends a private section on a line that touches a frame: one that starts inside a frame
    and runs past its closer, or one inside a pair refused for crossing a boundary. A forged marker can only lengthen
    a redaction.
  - Every `source="data"` prompt section has all its line breaks turned into `\n`, not only `\x1e`.
  - The sections that wrote their own `=== X ===` header into their content (User Request, New Instructions,
    Active Protocols, Current Observation, Agent States, What you perceive right now, Statistical Patterns) render
    header-separate, so a line break in a stored field cannot forge a section line. Rendered prompt bytes change
    once (prompt-cache prefixes flip).
