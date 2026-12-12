# #1753 approach: one prompt line grammar

Status: BUILT. #1925 implements this note (merged 2ff565311, 2026-12-10, closing #1753); §7 lists where the build
departs from it, and where they differ the code and §7 win. This is v2 (2026-11-30), kept as the design record:
design pass 1 is folded in (an attacker lens, plus an architecture and wire lens), and the owner decisions are in
§5. Issue: #1753 (`security`). The unification builds on #1870, #1752's exec-prompt fix, which adds three lines to
`PLAIN_BOUNDARY_LINES`.

## 1. The defects

`utils/content_safety.py` holds two answers to the question "is this line a section boundary":

| | predicate | lines | break set | users |
|---|---|---|---|---|
| framing (#1519) | `is_section_header` | `=== X ===`, all-caps `NAME:` | `split_lines` (`str.splitlines`) | `frame_spans` refusal, `frame_tool_output` quoting |
| redaction (#1739) | `is_section_boundary_line` | `=== X ===`, `PLAIN_BOUNDARY_LINES` | `normalize_line_breaks` + `split("\n")` | `neutralize_section_body`, `_ends_section`, `PromptBudgeter.add` |

`frame_tool_output` quotes lines that match either predicate. Redaction reads both in only one place,
`_section_openings`. Elsewhere the two disagree at the edges:

- **Bare lines on each side.** `neutralize_section_body` leaves a `NAME:` line bare, and `frame_spans` does not
  refuse a pair across a plain boundary line.
- **Pieces versus lines (item 1).** `frame_spans` checks `split_lines` pieces, while redaction reads `\n` lines.
  - A `\n` line that holds a U+2028 can match a `.*` rule as a whole, such as
    `=== CWD Context (read-only: a<U+2028>b) ===`, while none of its pieces is a header.
  - Probed on main: the pair is accepted. The redacted output is unchanged, because the framed line is body
    either way. Only the gate and the report differ.
- **Lines that cross a closer (item 2).** `_section_end` asks whether a line lies *wholly* inside a frame. A `\n`
  line that starts inside a frame and runs past its closer can therefore end a section. Reaching that needs a
  forged closer, which is an already-covered class.
- **Data-section breaks (item 3).** `PromptBudgeter.add` turns only `\x1e` into a line break in data sections.
  Every other break survives until the headed-section neutralizer runs, and header-less data sections never reach
  that neutralizer.
- **Confirmed (probed on main):** `_redact_text`'s `_PATH_PATTERN` rewrites the frame rule's literal closer.
  - On every cloud dispatch, `TOOL_OUTPUT_RULE` reads `... and <<[REDACTED_PATH] id=...>> with the same id ...`.
  - The exclusion `/(?!TOOL_OUTPUT id=[0-9a-f]+>>)` covers only a real hex id.
  - So the model is told a rule it cannot apply, and the report claims `file_paths` was redacted on every framed
    dispatch.
- **Confirmed in design pass 1 (reproduced):** `_SECRET_PATTERN` can delete a real closer.
  - Its `\s*` after `[:=]` crosses a line break. A frame body whose last line ends `API_KEY:`, `token=` or
    `secret:` therefore loses the next line's real closer to `[REDACTED_SECRET]`.
  - The cloud model then gets an orphan opener, and reads everything after it as framed data, the operator's
    closing instruction included.
  - The router's stray-marker pass runs before redaction, so nothing repairs it.
  - Any tool output that ends `token:` triggers it. No attacker is needed.

## 2. The design: one grammar in `content_safety`

- **One break set, one splitter.**
  - `_LINE_BREAK` plus `\n` is exactly `str.splitlines`' break set; pass 1 checked this over all of Unicode. So
    `split_lines` keeps using `str.splitlines`, and a test pins the equivalence in both forms.
  - Without `keepends`: `split_lines(t) == normalize_line_breaks(t).split("\n")`, minus the trailing empty piece.
  - With `keepends`: each chunk keeps its *original* break, so CRLF stays two characters and `_opening_rule`'s
    offsets hold.
- **One boundary predicate.** `is_prompt_boundary_line(line)` is the union of three shapes, compared after
  `strip()`: a `=== X ===` line, an all-caps `NAME:` line, or a `PLAIN_BOUNDARY_LINES` line.
  - `is_section_header` and `is_section_boundary_line` are removed in this PR, and their callers move: two inside
    `content_safety`, `cloud_redaction::_ends_section`, and two tests. An alias with no removal check would keep the
    two-grammar reading alive.
  - `neutralize_section_body` and `frame_tool_output` quote it, and `frame_spans` refuses a pair across it.
  - `_ends_section` still ends a section only on a *known* boundary. Every `NAME:`-shaped rule is already in
    `PLAIN_BOUNDARY_LINES`, so the union adds candidates but no new ends.
- **Pairing reads both views (item 1).**
  - `frame_spans` refuses a pair when any `split_lines` piece, or any whole `\n` line, between the markers is a
    boundary line.
  - `_EQUALS_HEADER`'s `.` matches U+2028 and the other breaks, so the whole-line view catches the CWD example
    above.
  - No `_rule_for` clause is needed. It would create an import cycle and tie pairing to the redaction policy. Every
    `_SECTION_RULES` pattern is a `=== … ===` line or a plain line, which
    `test_cloud_redaction_headers::test_every_boundary_is_neutralized_inside_a_body` pins.
  - Rejected alternative: excluding breaks from the `.*` rules. No producer can emit a private header that holds a
    break, because `check_section_header` raises on one. So the alternative would only lose over-redaction on
    header-shaped data, while editing every rule and disagreeing with how readers render U+2028.
- **Refusal is *not* monotone for section ends** (pass 1, reproduced).
  - `_section_end` keeps a framed line from ending a private section. A pair that is newly refused would turn its
    body lines back into lines that can.
  - So "can this line end a section" reads every region from an opener to the next closer of its id, refused pairs
    included. `frame_spans` returns those regions as a fourth value; openings and every other consumer keep the
    strict spans.
  - This is not reachable today, because every private body is neutralized. The defence-in-depth layer must still
    not weaken, so a test drives an unneutralized body.
- **Frame contact (item 2).**
  - `_section_end` treats a `\n` line that *overlaps* any such region as body, so the line never ends a section.
    Today that holds only for a line wholly inside a complete frame.
  - This fails closed: a forged closer can only lengthen a redaction.
  - A blank line exactly at a region edge counts as inside.
- **Data-section breaks (item 3).**
  - `PromptBudgeter.add(source="data")` applies `normalize_line_breaks` to the content, replacing the `\x1e` special
    case.
  - It runs before `framed_section`. Normalization can only remove markers, never create them, because
    `_FRAME_MARKER` excludes `\n`. Pairing at add time then sees what the whole-prompt readers see.
- **`_redact_text` never edits a marker.**
  - `_PATH_PATTERN`'s exclusion becomes `/(?!TOOL_OUTPUT id=(?:[0-9a-f]+|\.\.\.)>>)`, covering a real closer or the
    rule's literal `id=...`. Probed: a path after `id=` is still redacted.
  - `_SECRET_PATTERN`'s separator becomes `[ \t]*`, so a value never starts on the next line.
  - A property test checks that redaction keeps every `frame_spans` span of its input.

## 3. Neighbours the issue lists

**A frame rule line ahead of a `header=None` section's own header, and unframed stored fields in the dormant table
sections.** These share one fix.
- **Which sections:** these sections write their own `=== X ===` into their content:
  - `_render_concepts`, `_render_knowledge`, `_render_causal`, `_render_valence`, `_render_motor_programs`;
  - user_request, active_protocols, agent_states, auto_sense, statistical_patterns, held_inputs.
- **The fix:** they render header-separate (`header=`). The header is always first, the frame rule sits under it,
  and the body is neutralized. A newline in `concept.category`, `entry.source_layer`, `rel.type` or `pred.valence`
  then cannot forge a line.
- **The pin:** `test_every_private_section_is_added_header_separate_and_dynamic` is relaxed from "header-separate ⇒
  private" to "private ⇒ header-separate".

**A whole-line redaction that orphans an opener.** Kept as is. An orphan fails closed (`drop_unbalanced_frames`
and the router's stray-marker pass), and a test pins that.

## 4. Who sees a change

Rendered bytes change:
- A headed body's whole-line `NAME:` lines gain `| `. An AST scan finds none written by the builder inside a headed
  body; the only ones are data lines from speech, CLI, comms, the conversation, tool results and the context pool.
- The self-headed sections above gain a neutralized body.
- Data sections have `\r\n` and their other breaks turned into `\n`.
- The frame rule and real closers survive redaction intact.

Consequences:
- **Prompt cache:** prefixes flip once.
- **Fixtures:** none pins prompt bytes, so no golden regenerates.
- **Survey owed in the build:** a `source="data"` section that shows *file* contents loses CRLF. A later `edit_file`
  old-text match on a CRLF file could then miss.
- **Legacy frames:** a frame stored before #1519 that holds a plain boundary line is now refused. Elsewhere it is
  dropped whole, the same accepted fail-closed class as #1519's `NAME:` case. On the exec path the router defangs
  it in place, so its body shows unframed, as happens today for `NAME:`.

Out of scope: a third, builder-only grammar. It is `prompt_builder::gate_on_roster` (`line.startswith("===")`) plus
the conversation truncators' raw `\n` splits, and the data-section normalization makes it safe.

## 5. Owner decisions (asked together at the start; DECIDED 2026-11-30: G1–G3 and G5 option (a); G4 option (a), so the two `_redact_text` defects ship first as their own small PR)

- **G1 (union predicate; changes the rendered bytes of headed bodies).**
  - (a) **Recommended:** the union everywhere, with the old names removed now.
  - (b) Keep two predicates and compose them at every reader.
- **G2 (item 1).**
  - (a) **Recommended:** pairing reads both views.
  - (b) The rules exclude breaks.
- **G3 (item 3).**
  - (a) **Recommended:** full break normalization for every data section.
  - (b) Headed sections only.
- **G4 (packaging).**
  - (a) **Recommended:** the two live `_redact_text` defects ship first, as one small PR, because they hit every
    framed cloud dispatch today. The unification follows after #1870.
  - (b) Everything in one PR after #1870.
- **G5 (self-headed sections).**
  - (a) **Recommended:** render them header-separate, and relax the pin.
  - (b) `framed_section` sniffs a leading header line. That is a special case, and their stored fields stay
    un-neutralized.

## 6. Tests and guards

- **One-grammar test:** for every line shape × every break, the neutralizer, the frame quoter, the pairing refusal
  and the redactor's candidate set agree.
- **Reproducers:** red-first tests for items 1–3, the refused-pair section end, and both `_redact_text` defects,
  each with a deletion probe.
- `test_cloud_redaction_headers.py` stays the producer pin.

## 7. As built (#1925)

The build follows §2 and the §5 decisions: one predicate, `content_safety.is_prompt_boundary_line` (G1); frame
pairing reads both the `split_lines` pieces and the whole `\n` lines (G2); data sections normalize every break
(G3); self-headed sections render header-separate (G5). It departs from the note here:

- **§4 was wrong about fixtures.** The orchestrator characterization golden pins the narrator's request text, so it
  was regenerated (`3408118a`, the changed lines only). The operator's multi-line request now shows a blank line as
  `|`.
- **§4 was wrong about builder `NAME:` lines.** The exec prompt's builder `NAME:` lines render with `| `.
- **More self-headed sections.** `body_state` and `entity_context` had the same root cause and were fixed too.
  `build_observation_section` now returns its body without the header.
- **A guard the note did not plan.** `PromptBudgeter.add` refuses a header-less data section that writes its own
  boundary header, unless the section is on `SELF_HEADED_SECTIONS` (allowlist owner-approved 2026-12-05).
  `gate_on_roster` stays the named builder-only exception, and a structural test fails if a second grammar
  reappears.
- **Prefetch is framed.** Workspace file contents and summaries are framed like `read_file` results, every
  rendered name, path and topic is flattened to one line, and the frame's overhead counts against prefetch's
  budget.
- **Router order.** The stray-marker pass runs after cloud redaction, inside each provider attempt, so redaction
  sees a refused pair before its markers are defanged.
- **The §4 CRLF survey.** Text-mode reads already normalize line endings. Only prefetch's `\f`, `\v`,
  `\x1c`–`\x1e`, `\x85`, U+2028 and U+2029 change, and they are now framed.
- **Residual, not new.** `edit_file` can miss old text copied from a framed file where the frame quotes or defangs
  it (as `read_file` results always could). Reversing frame quoting in `edit_file` is a separate change; deferred
  because: design-pass.

The invariant and its Regression guard live in `docs/agents/runtime-tools.md` §3.
