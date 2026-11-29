- **A model that keeps naming a refused tool no longer loops** (#1549). When a dispatch gate refuses a tool (the
  wrong mode, a policy ceiling or pin, an inactive scene, offline), the refusal now shares the hard rejection's
  follow-up cap: the model is told the tool did not run and re-plans at most twice in a row, then the turn ends.
  This holds on every path that runs an action (the autonomous loop, a confirmed action, an approved plan, the
  PLANNING drain) and for a parallel batch whose every action was refused. One path is not capped yet: a
  confirmation that a simulation's response policy answers counts as fresh user input and resets the count
  (#1845). In substrate-primary runs a refused tool no longer queues a follow-up, as a hard rejection never did.
  A refused follow-up's tool name is sanitised before it reaches the prompt.
- **A parallel-batch action the autonomy level rejects is booked like a single rejected action** (#1550): it is
  audited, labelled "Rejected by autonomy:", and still books its learning negative, now under the same outcome
  key as a single rejection.
