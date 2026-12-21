- **A Minecraft bridge refusal is reported as busy, not as "no world state"**: `MinecraftClient.connect` with a
  confirm window now closes the attempt, which waits (bounded) for the reader, before it reads the events. Before, a reader still
  handling the bridge's `bridge busy` line when the window ran out logged it after an empty read, so the error named
  the wrong cause. A busy refusal on an earlier attempt is now also named when the last attempt simply timed out. A reused client
  no longer passes the confirm on its previous connection's state.
