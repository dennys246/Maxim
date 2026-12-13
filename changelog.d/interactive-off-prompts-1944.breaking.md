- **A critical prompt nobody can answer is refused outside a clean simulation** (#1944): with interactive mode off,
  a critical `request_interaction` (a plan approval or safety decision) that gets no answer (no handler,
  `NonInteractiveHandler`, a handler that raised or timed out) returns a refusal ("no one was available to answer",
  `metadata["refused"]`, booked NEUTRAL, no tool pain) unless the run is a clean sim (its bridge stamped clean, no
  hardware behind its executor; the loop's own reading wins over the registry's). With interactive mode off, outside
  a clean sim, the loop's three gating prompts follow one rule (`loop_controller.refuses_for_no_person`):
  - a plan at the plan-approval prompt is refused `refused_no_person` (a machine refusal, no NAc) instead of
    machine-approved, and a sim's response policy no longer answers it;
  - at PLANNING, a proposal is refused `refused_no_person` and never queued, instead of machine-approved into the
    queue;
  - at SUPERVISED, an action confirmation ignores a sim's response policy (console talk's `auto_approve` answered
    it as SIM); the loop's own "yes" answers it, which is refused `needs_person` (a machine refusal, no NAc).
  In a clean sim all three gates behave as before, and with interactive mode on (or auto) nothing changes. Where a
  default is used because no one answered, the tool now says `No one answered; the default was used: <value>`,
  never `User responded: ...`.
  What changes for existing runs:
  - `--interactive false` CLI scripted scenarios and the Minecraft harness refuse plans at plan approval that were
    machine-approved before, and a headless PLANNING run refuses what it used to queue as machine-approved;
  - with interactive mode off, console talk and adopted console campaigns refuse plan approval, queued approvals and
    SUPERVISED confirmations (their bridge's response policy no longer answers them); with it on, talk is unchanged.
    Their percepts still bind SIM (an adopted campaign's DM lines are not judged by the voice ceiling);
  - any experiment re-run on these paths will shift.
  Migration: `RequestInteractionTool(...)`, `build_tool_registry(...)` and `SimulationBridge(...)` take a required
  keyword-only `approval_exempt: bool` (a bridge used to stamp every source clean, which also exempted it); it is the
  approval exemption only: every bridge's source is still stamped sim-generated (`clean_sim`, the SIM binding), and
  the exemption is the source's new `approval_exempt` stamp, read by the loop as `SimulationAdapter.approval_exempt`
  (an audio-orient `CompositePerceptSource` now binds SIM, as its bridge's source does, but is never approval-exempt:
  with `MAXIM_SIM_AUDIO_ORIENT` on the run is never approval-exempt, so under `--interactive false` its plans, PLANNING
  proposals and confirmations are refused, as before this change). Pass `True` only
  for a throwaway simulation agent with no person's channel and no hardware. `interactive.prompts.refuses_unanswered`
  takes `approval_exempt=` and `tools.display.withdraw_clean_sim` is now `withdraw_approval_exemption`.
