- **One prompt line grammar for untrusted-text framing and cloud redaction** (#1753): `content_safety` held two
  answers to "is this line a section boundary" (#1519's framing, #1739's redaction), which disagreed at the edges.
  Now one predicate, `is_prompt_boundary_line` (a `=== X ===` header, an all-caps `NAME:` line or a plain boundary
  line), one splitter and one break set serve the section renderer, frame quoting, frame pairing and cloud
  redaction; `is_section_header` and `is_section_boundary_line` are removed, and `frame_spans` returns a `FrameScan`
  (`spans`, `orphan_openers`, `orphan_closers`, `regions`).
  - A neutralized body now quotes a whole-line `NAME:` with `| `, including the exec prompt's builder labels inside its
    redacted tail (`| DEFAULT NETWORK ESCALATION:`, `| SUGGESTED ANALYSES:`). Frame pairing refuses a pair across a
    plain boundary line or across a `\n` line that is a boundary as a whole (a U+2028 inside a `=== X ===` line).
  - Cloud redaction no longer ends a private section on a line that touches a frame: one that starts inside a frame
    and runs past its closer, or one inside a pair refused for crossing a boundary. A forged marker can only lengthen
    a redaction.
  - The router's stray-marker pass now runs on what each provider attempt sends, after cloud redaction: run first, it
    defanged a refused pair into two orphans, so redaction lost the region that kept its lines from ending a private
    section. Local attempts are still covered, and a fallback attempt does not count its markers twice.
  - Every `source="data"` prompt section has all its line breaks turned into `\n`, not only `\x1e`, and a header-less
    data section that opens with its own header is refused unless it is a builder composite
    (`prompt_budgeter.SELF_HEADED_SECTIONS`).
  - The data sections whose own `=== X ===` header was written into their content now pass it as `header=`, so a line
    break in a stored field cannot forge a section line: User Request, New Instructions (both prompt paths), Active
    Protocols, Current Observation, Agent States, What you perceive right now, Statistical Patterns, Body State (the
    header now comes from `Embodiment.body_state_prompt_parts`, carried as `StructuredContext.body_state_header`) and
    the SEM entity context (`build_entity_context_section` now returns `(header, body)`). `build_observation_section`
    now returns the body without its header.
  - Prefetched workspace file contents and summaries are framed as untrusted data, as a `read_file` result is (the
    frame counts toward prefetch's character budget), every file name, directory, topic and glob pattern prefetch
    shows is flattened to one line (git allows a line break in a path), and the modification section's original
    reasoning is neutralized.
  - Rendered prompt bytes change once (prompt-cache prefixes flip). Among them: a header-separate body marks its blank
    lines with `|`, so a multi-line request (the orchestrator narrator's kickoff goal) now shows `|` on its blank lines.
- Prefetch's priority (CRITICAL when it carries a discovery plan) is decided from the text outside tool-output frames only, so a workspace file containing "DISCOVERY PLAN" cannot raise it (#823's rule).
