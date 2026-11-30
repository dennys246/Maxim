- **A simulation's "yes" to a confirmation no longer resets the refusal follow-up cap** (#1845): the cap (#1413,
  #1549) now starts a new turn only on input a person addressed or a simulation narrator's percept, never on a
  reply the loop makes to its own pending prompt (a response policy's answer, the non-interactive auto-yes, a
  timeout retry's answer). Before, a model that kept naming a gate-refused tool that needed confirmation re-planned
  on every confirmation for the whole run. The refused follow-up also keeps the person's question as its original
  query instead of the "yes".
