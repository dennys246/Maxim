- **A room-mic voice turn can no longer run anything above the voice ceiling without a typed confirmation**
  (#1729, #1519 part b). A wake-word turn (`pending_voice_input`) was bound as a typed operator, so a room-mic or TV
  "yes" approved writes, and every action ran at AUTONOMOUS. Voice turns now bind `InputSource.VOICE`, and every
  action carries the least-trusted human input rendered as an instruction in the request that proposed it (an
  origin nobody can name counts as voice). Single bounded motions and speech (`move`, `track_target`,
  `focus_on_sound`, `novelty_track`, `respond` unless it writes a file, `speak`) still run; anything else
  (`use`, `maxim_command`, `focus_interests`, file writes, shells) needs a typed operator's "yes". New user-visible
  refusals and messages:
  - the confirm reason `voice turn: <tool> above the voice ceiling` (`unverified request: ...` when the origin is
    UNKNOWN); a voice, loop or sim "yes" to it is refused `needs_person` ("a voice answer cannot approve it, so it
    was refused");
  - `voice rate cap`: at most `voice.max_actions_per_minute` voice-origin actions per minute (default 6, follow-ups
    included; env `MAXIM_VOICE_MAX_ACTIONS_PER_MINUTE`; config format 1.6), the next is refused;
  - with no typed channel attached (no interactive TTY or display; interactive mode merely on is not one), such an
    action is refused at once as `refused_no_operator_channel` ("<tool> was not run: a voice turn asked for <tool>,
    and no typed channel is attached to confirm it. Type the request to have it run.", "an unverified request" in
    place of "a voice turn" for an UNKNOWN origin), spoken through `respond`;
  - with one, it parks behind the confirmation prompt and the robot says "I need a typed confirmation to run <tool>:
    a voice turn cannot approve it." (or "an unverified request cannot approve it.")
  - A sim's words bind SIM only from a clean sim's source (a `SimulationBridge`'s, or the sim orchestrator's own
    narrator source) with no hardware behind it (a live robot or a modulator backend; a virtual body is fine); the CLI `--sim` scenario, minecraft chat and other sims bind UNKNOWN and are
    gated like voice.
  - The agent fallback and a parallel batch cannot ask a typed confirmation, so there such an action is refused (a
    machine refusal, spoken; `refused_voice_ceiling`), and a voice rate-cap refusal (`refused_voice_rate_cap`) books
    no NAc negative. `respond` counts as a bounded reply when it would not save a file (`output_type="cli"`, or `"auto"` with a short
    plain reply, by `ResponseOutput`'s own routing); a code block, table or long reply is gated.
  - Two new WARNINGs: "Cannot read the signature of ... it is not passed origin=" (an agent whose `publish_arrival`
    signature `inspect` cannot read) and "<Tool>.effect_for failed (...): judged by its declared effect".
  - A voice action over the rate cap is refused before the plan-approval prompt (never parked behind it or
    auto-approved), and a parallel batch says the cap's own refusal ("... Wait a minute, or type the request.")
    rather than asking for a typed request. The spoken gate messages are not agent actions: they no longer appear
    as `respond` actions in a sim's action record or count as a rewarded `respond`.
  - A tool class that holds a live robot handle declares `holds_hardware = True` (`maxim.tools.base.Tool`); a sim
    whose tools include one, or whose body has a backend attached (`SpecModulator.has_backend`), is gated like voice.
- **Embedder API changes (M104).** `AutonomyController(...)` and `AutonomyController.from_dict(...)` take required
  keywords `tool_resolver=` (`maxim.runtime.tool_policy.ToolResolver(registry)`, or `UNBOUND_TOOL_RESOLVER`, which
  gates every tool) and `voice_max_actions_per_minute=`; its
  `action_verdict`, `can_execute_action` and `approved_action_denial` take a required keyword `origin=`
  (`maxim.utils.input_source.InputSource`). `make_text_percept` and `PerceptionAgent.process_observation` take a
  required keyword `origin=`. An agent's `publish_arrival(state, text, *, source)` is now passed `origin=` (the
  arrival's bound `InputSource`) when its signature accepts it; an embedder agent written without it keeps working,
  and what it contributes counts as UNKNOWN. **An `Agent` or `MaximAgent` subclass that overrides `publish_arrival`
  with the old signature and calls `super().publish_arrival(...)` without `origin` now raises `TypeError`** (the base
  `Agent.publish_arrival` takes `origin=` as a required keyword too). A third-party tool
  whose effect includes `ACTUATE` is gated on voice turns unless its class declares `bounded_actuation = True`; a tool
  class may define `effect_for(params)` to narrow (never widen) one call's declared effect.
