- **An observation text no longer waits in a slot a later tick can overwrite** (#1928): the agentic loop used to
  leave a text that did not address the agent (a sim's vision or scenario line, game chat) in `state.data["cli_input"]`
  until §3 published it, and any later merge carrying a `cli_input` key (None or a new line) erased it before memory
  heard it. Every observation text is now published when it arrives, and the observation's `cli_input` set leaves
  `state.data` at arrival, by identity. Behaviour changes:
  - Non-addressed observation text is published to memory when it arrives, under its own source (`minecraft`,
    `vision`, ...; a source spelled `comms:` becomes `observed:comms:...`), as observed content (`Percept.content`),
    never as `cli_input`. It used to be published only if it survived until §3, and then stamped `"cli"`.
  - A non-addressed text no longer triggers ExecAgent's urgent proposal, the wake word, the 0.9 salience boost or a
    hard override (a game chat line "time to sleep" is no `request_sleep`); the salience and novelty triggers still
    apply. The double turn (a text taken at §1.2 and fired again at §3) is gone.
  - `ReachyEnv.step` no longer consumes the cli-log tail (`observe(consume_input=False)` omits `cli_input`); the next
    tick's `observe()` delivers a line typed during a tool run as operator input. The agentic loop's follow-up merges
    strip a `cli_input` / `cli_input_field`, with one WARNING per environment type when the dropped text is truthy.
  - Provenance: sim text §3 used to stamp `"cli"` now renders as external.
  - A non-addressed text's arrival publish never adds it to memory's typed inputs (`_cli_inputs`), so the publish alone
    puts nothing in `loop_submit`'s held-input fold or new-input scan; once taken it is the tick's input as before
    (`store_user_input` -> `record_command`). It does not count as `had_user_input` in consolidation; staged episodic
    formation keeps its words in `Perception.observations["text"]` (only for such an arrival percept, marked by
    `Percept.observed_arrival`, which never crosses a wire), which recall and search read.
  - A text waiting in the deferred input slot is submitted once, when it is taken, not also by the scan, the follow-up
    fold or the #1451 re-plan. A restored `RuntimeState` no longer carries a `cli_input`.
  - The context scan moved onto the shared `is_unread_input`, so it now skips `[ACTION_FOLLOWUP` lines too.
  - A raising `publish_arrival` is logged (Stage-1 `swallowed_exception`) and the input kept, on the addressed path
    too, instead of raising out of the tick.
  - `run_agent_loop` over a `ReachyEnv`: the episode snapshot after a step keeps the tick's `cli_input` (`step` no
    longer returns `cli_input: None`).
  - Embedder API: `publish_arrival` takes a new required keyword `addressed=` (on `Agent`, `PerceptionAgent` and
    `MaximAgent`); an override that does not accept it is still called for addressed arrivals, and is not called for
    non-addressed ones. `loop_controller.is_unread_input`, `set_aside_run_end` and `take_replan_inputs` take a
    required keyword `waiting=`.
