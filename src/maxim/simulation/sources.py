"""PerceptSource protocol — abstraction for percept origins.

Any system that produces Percepts (hardware, scenarios, replay, CLI,
or future external adapters like Mineflayer/Minecraft) implements this
protocol. The agent pipeline consumes Percepts without knowing their
origin.

Adapter contract (CC8, 2026-04-29 audit)
---------------------------------------

The four required members below — ``name``, ``next_percept()``,
``is_exhausted()``, ``capabilities`` — are the public adapter contract.
A non-sim adapter (e.g. a Mineflayer Minecraft client) implementing
exactly these four can drive the agent loop with no orchestrator,
narrative-phase, or conversational-turn dependency.

What the protocol does NOT assume:

- **No orchestrator coupling.** The agent loop calls ``next_percept()``
  on its own schedule; the source is free-standing.
- **No narrative phase coupling.** Phase progression is sim-orchestrator
  business; sources do not know about acts, encounters, or DM hooks.
- **No conversational turn assumption.** Sources are polled — they may
  return ``None`` for arbitrarily many ticks, then a single ``Percept``,
  then ``None`` again. The driver is turn-based but a source need not
  align with conversational turns.
- **No tool-registry coupling.** Sources produce percepts; tools are
  registered separately and called by the executor.

Optional extensions (duck-typed)
--------------------------------

The agent loop and simulation adapter probe for two optional methods
via ``hasattr`` / ``getattr`` — implementing them is not required, but
some integrations benefit:

- ``has_pending() -> bool`` — fast pre-check used by the agent loop's
  idle-skip heuristic (``runtime/agent_loop.py``). Implementations that
  buffer percepts can return ``True`` to wake the loop sooner. Default
  behavior (when absent) treats the source as always potentially
  pending.
- ``advance_step() -> None`` — called once per loop tick after
  ``next_percept()``; lets scripted sources advance an internal clock.
  Live sources (hardware, CLI, Minecraft) typically do not implement it.
- ``experience_turns() -> int`` plus ``experience_us_per_turn: int`` —
  declares a **turn-based** world (memory-strength Phase 2 decision 1):
  the agent's experience clock advances by the new turns times the
  quantum, instead of by elapsed world time. A turn is the world moving
  on (a new message), not a delivered percept. Absent means a real-time
  world (the default). See ``runtime/experience_time.py``.

- ``note_parked() -> None`` plus ``parked_at() -> float | None`` — the
  agent loop calls ``note_parked`` on every pass where it is PARKED (no
  wake source and its last LLM job consumed or never submitted;
  ``runtime/loop_gates.py::_note_parked``), and the sim bridge reads
  ``parked_at`` (wall time) to call a turn ``settled`` only when the loop
  parked after the turn's injection and its last action (B4 prereq 4).
  Absent means the bridge can never prove the AUT finished, so every
  settle break reads ``settle_cut``. ``ConversationalSource`` implements
  both.

These extensions are optional and additive; new ones may be introduced
post-1.0 with the same duck-typed-with-default pattern. Adapters that
do not implement them get sensible defaults at the call sites.

Network-backed adapter case (C10 prep; DEFERRED, not shipped)
--------------------------------------------------------------

A perception peer that runs on-device STT / vision / sensors and ships
event-shaped percepts to a leader WOULD be a Protocol-conformant
``RemotePerceptSource``. It does not exist: no such module was written,
``mesh/message.py::MeshMessageType.PERCEPT_PUSH`` (with ``EXPERIENCE_OFFER``
and ``CAUSAL_LINK_SHARE``) has no producer, and ``mesh/bus.py::LocalMessageBus``
is in-process only, so live percept sharing does not exist at any layer
(bugs ledger D46). The design is owned by
``docs/plans/deferred/mesh_perception_transport.md``; what follows is that
design's contract, kept here so a future adapter fits the current shape.
The existing four-member contract is sufficient — adding required Protocol
members post-1.0 would break every third-party ``PerceptSource``
implementation, so the network-adapter case is deliberately fit within
the current shape. The expected behavior of each member for a remote
adapter is:

- ``name: str`` — by convention ``f"remote:{node_name}"`` where
  ``node_name`` matches the peer's entry in ``mesh.yml``. The
  ``"remote:"`` prefix lets the agent loop distinguish network-backed
  sources from local ones in structured logs without adding a new
  Protocol member.

- ``next_percept() -> Percept | None`` — **MUST be non-blocking and
  MUST NOT make a synchronous network call.** Reads from a local
  in-process inbox populated by a separate transport-layer thread or
  async handler that consumes ``PERCEPT_PUSH`` envelopes from the
  perception transport. A blocking implementation would re-introduce
  the per-tick HTTP-cost class of bug the Plan 3 R2.5 single-call
  invariant on ``_MaximPeerBackend`` was earned to close. Returns
  ``None`` when the inbox is empty (idle cycle) — the agent loop
  treats this identically to a local source with no fresh percept,
  so transient peer unreachability looks like "no percept right now"
  to the loop. Observability for the unreachable case is the
  transport layer's job (structured log + counter), not this
  adapter's.

- ``is_exhausted() -> bool`` — False unless the peer has signaled
  end-of-stream explicitly (deliberate shutdown), not for transient
  network failures. Lying about exhaustion on transient unreachability
  would cause the agent loop to drop the source permanently when the
  peer recovers a moment later.

- ``capabilities: set[str]`` — populated from the peer's capability
  handshake at connect time (e.g., ``{"vision", "audio",
  "proprioception"}``). Treat unknown strings as opaque rather than
  reject; new sensors are additive.

- ``has_pending() -> bool`` (optional) — True iff the local inbox has
  at least one buffered percept. Exposing this lets the agent loop's
  idle-skip heuristic wake the loop sooner when a percept lands
  between ticks.

The architectural invariant "network-backed PerceptSource is
non-blocking-by-design" is pinned in CLAUDE.md. Any future Protocol
revision proposing a blocking variant adds a parallel Protocol — this
one does not change.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from maxim.agents.bus import Percept


@runtime_checkable
class PerceptSource(Protocol):
    """Produces Percepts from any origin — hardware, scenarios, replay,
    CLI, or external game/world adapters (Mineflayer, etc.).

    See module docstring for the adapter contract: what the protocol
    does and does not assume, plus optional duck-typed extensions
    (``has_pending``, ``advance_step``).
    """

    @property
    def name(self) -> str:
        """Human-readable source identifier."""
        ...

    def next_percept(self) -> Percept | None:
        """Return the next Percept, or None if no percept is available.

        Non-blocking. Returns None when the source has no new percept
        (idle cycle) or is exhausted (scenario complete).
        """
        ...

    def is_exhausted(self) -> bool:
        """True when this source will never produce another Percept.

        Always False for live sources (hardware, CLI, persistent
        external adapters).  True for scenarios/replays after last
        percept is emitted.
        """
        ...

    @property
    def capabilities(self) -> set[str]:
        """What kinds of Percepts this source can produce.

        Values: {"vision", "transcript", "cli", "comms", "proprioception"}
        Used by the pipeline to skip irrelevant subsystems. New
        capability strings may be added by external adapters; consumers
        should treat unknown capabilities as opaque rather than reject.
        """
        ...
