- **An agent is offered "think first" only on a turn that can continue the thought** (#1054): with a bio stack,
  every turn's prompt invited `ready_to_act: false`, but follow-up deliberation runs only when the PFC gate passed,
  so a not-ready answer on a gate-rejected turn (and on every typed CLI or `maxim.run` turn, whose input the gate
  never reads) was dropped and the turn did nothing. Gate-rejected turns now carry no think-first option.
