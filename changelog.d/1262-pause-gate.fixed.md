- **`/pause` in a simulation now pauses it** (#1262): everything that acts on the agent under test waits at the bridge
  until `/resume`: the narrator's `send_message` and its pain, damage, actor and sensor tools, the DM, campaign,
  generative and fixture runners (the cradle mother's tick included), and a sub-simulation's dispatches. The hold
  comes before the turn opens, so the agent's replies to the operator while paused are no longer counted as the held
  probe's response. A run that ends during the pause sends nothing more: the narrator's tool reports the probe as not
  sent, and a campaign stops (a generative one as `yielded`) instead of recording a turn that never happened. Before,
  `/pause` only queued a request that the narrator stop, behind its follow-up chain, so its next probe still reached
  the agent.
