- **Talk with a body and `maxim.run(robot=...)` stay conversational, by design** (#1841): `MaximHandle(body=...)`
  wires the body into the executor (pain bridge, campaigns) but never gives talk the embodied prompt, which forbids
  the generic `respond` that talk replies with; `maxim.run(robot=...)` matches `maxim --robot`. The `body=`
  docstring now says so.
