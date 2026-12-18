- **A critical `request_interaction` read at end of input now refuses instead of "answering"** (#1944, PR B3): with
  nothing on stdin, the plain prompt handler used to return an empty answer that the tool reported as
  `User responded: `. A read that took nothing (`answer_source` `default`) is now treated as no answer, so a
  critical request with no person to ask refuses (D4b) and any other request says the default was used.
