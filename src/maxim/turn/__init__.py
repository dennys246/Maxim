"""The turn policy the agent under test and the bare-LLM floor arm share (B2 #1352, docs/plans/b2_bare_llm_approach.md).

What one turn of an agent loop does around the model call, independent of the bio stack: the planning-failure budget
and which proposals are dropped and how a drop is classified (``planning``), the consecutive same-tool cap
(``caps``), the refusal follow-up cap (``refusal``), the stall surfacing and its ``_llm_unavailable`` record
(``stall``), when a reply is lost and the fallback text that answers it (``fallback``), the corrections a
planning retry carries (``corrections``), the call timeout, the
timeout-retry prompt and the machine's own answer to it (``timeout``), the tool roster and the mode it is read under (``mode``), the
follow-up rendering (``followup``), the observation text (``observation``) and the per-percept sensing
(``auto_sense``).

Policy STATE lives here too (``PlanningBudget``, ``RejectionCounters``); the AUT's ``LoopController`` composes it
and keeps its old attribute names as delegating properties. Policy functions take that state and the run's
handles (executor, autonomy controller, sim), never the AUT's ``ctrl``.

**Layer rule** (``utils/audit.py::LAYER_RULES["turn"]``): no import of the canonical bio list (``BIO_LAYERS``),
``maxim.runtime`` or ``maxim.agents``, at any scope. The AUT's loop calls this package, never the reverse; the old
names in ``runtime``/``agents`` re-export from here. The transitive half is ``tests/unit/test_turn_bio_free.py``.

This ``__init__`` imports nothing, so loading one leaf loads only that leaf's own closure.
"""
