- **An LLM call's identity is now bound at the boundary, and a request can no longer overwrite it** (#1227).
  Before, every planning call of the agent under test reported `agent_id="llm_worker"`, even inside a correctly
  bound scope: the worker pool dropped the context, and the worker then re-bound it from the request dict. A dict
  with no agent key blanked a bound scope, and threads with no scope (the DM, a sub-simulation, the console, the
  robot) carried no agent at all.
  - `agent_id` comes only from a run or thread boundary: `bootstrap.run_loop_stack`'s new required `identity=`,
    the orchestrator's scopes and the NPC pool. A call with no boundary is named `unattributed`, never blank.
  - Each LLM-calling component takes a required `role=` (a closed `CallRole`: `aut`, `narrator`, `npc`,
    `agent`). It binds that role around exactly one router call; a second call under the same binding counts as
    `unattributed`.
  - Every router counts its calls per (role, agent_id), the record a baseline-floor attribution claim (B0b)
    will read.
  - A request dict's `"agent"` / `"agent_id"` keys now name only the code path (`component`).
  - The robot's agentic runtime no longer raises `UnboundLocalError` when building its router fails: the router
    starts as `None`.
  - A new lint, `scripts/lint_request_identity.py`, refuses any identity write outside its allowlist, and any
    role binding that wraps more than one router call.
