- **`--interactive false` never reads stdin for a prompt, and an operator's typed text is bound to the operator**
  (#1944): with interactive mode off, the sim AUT's and the CLI agent's `request_interaction` handler is
  `NonInteractiveHandler` (it used to be the auto handler, which can read stdin). Text a person types into a running
  simulation (the narrator's `USER GUIDANCE`, lines sent to the agent, the goal of `/new`) binds
  `InputSource.OPERATOR` on the loop's path when a person can type it (a terminal on stdin, either reader), and
  console Talk chat binds OPERATOR; the lines Maxim writes for `/pause`, `/resume` and `/report`, piped stdin and
  in-fiction player speech keep the simulation's own origin.
