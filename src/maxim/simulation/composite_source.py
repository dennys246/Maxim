"""CompositePerceptSource — multiplex N child PerceptSources behind one seam.

The agent loop and orchestrator take exactly ONE ``percept_source``
(``agent_loop.py`` / ``orchestrator.py``). To feed a second channel (e.g. an
``AzimuthDoASource`` alongside the interactive ``ConversationalSource``) without
touching that seam, wrap the children in a ``CompositePerceptSource`` — it *is*
a ``PerceptSource``, so the single-source loop is unchanged; the multiplexer
hides inside the existing seam.

This is the thalamic relay body in embryo (modality-preserving multiplex), the
first slice of ``docs/plans/archive/thalamus_relay_design_pass.md``. Deliberately a
**dumb multiplexer**, NOT a routing-policy engine:

- ``next_percept()`` — deterministic ordered scan, **first non-None child wins**.
  NOT priority selection, back-pressure, or per-child rate limiting — that
  routing policy is exactly what earns the (deferred) thalamic coordinator, and
  baking the first channel's assumptions in here is the N=1 abstraction mistake
  this codebase has scars from.
- ``is_exhausted()`` — driven by the **exhaustible (scripted) children**;
  ``ambient`` children (perpetual-live sensors whose ``is_exhausted()`` is
  forever False) do NOT veto termination, or a live sensor would block a
  scenario-complete sim from ever self-terminating.
- **Injection / lifecycle** (``inject_cli`` / ``inject_pain`` / ``finish`` — the
  injection contract a multiplexer must honor *if* it becomes the bridge's
  ``percept_source``) route to the **single** child that implements each. A
  SECOND implementer of any of them raises at construction: addressed routing is
  the coordinator's job, not this dumb multiplexer's. (In the current audio
  wiring the bridge injects into its own ``ConversationalSource`` child directly
  and the composite is handed only to the loop, so this apparatus is
  tested-but-latent — cheap contract-completeness for the next wiring.)
- **Fan-out** (``advance_step`` / ``has_pending``) broadcasts to every child.

``[engineering]`` — this is un-flatten + multiplex mechanics, not a validated
"thalamus." It graduates only when the audio-orient experiment earns it.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

# Injection / lifecycle methods the orchestrator + bridge call on their
# ``percept_source`` (grounded in bridge.py:{142,223,241} + orchestrator.py:1977).
# Each routes to the ONE child implementing it. Adding a new such method here is
# the deliberate way to extend the contract; a SECOND implementer of any of them
# is the trigger to introduce the coordinator's addressed routing.
_INJECTION_METHODS = ("inject_cli", "inject_typed_line", "inject_pain", "finish")  # inject_typed_line: #1342 item 2


class CompositeRoutingError(RuntimeError):
    """Raised when an injection/lifecycle call cannot be routed unambiguously.

    Two shapes: >1 child implements the method (addressed routing needed — earns
    the coordinator), or 0 children implement it (the composite was asked to
    inject/finish but holds no source that can).
    """


class CompositePerceptSource:
    """Multiplex several child ``PerceptSource``s as one ``PerceptSource``.

    Args:
        children: ordered child sources; scanned first-to-last by
            ``next_percept``. Must be non-empty.
        ambient: the subset of ``children`` that are perpetual-live (e.g. a
            hardware sensor whose ``is_exhausted()`` never becomes True). They
            do NOT gate termination. Compared by identity. Default: none, so
            every child gates termination (correct for scripted-only composites).
            An ambient child must be SIM-GENERATED: it does not decide :attr:`clean_sim`, so a non-ambient sim
            source makes the whole composite bind SIM. A hardware-fed reader (``make_reachy_rest_doa_reader``) is
            not one: use it only when its run registers a ``holds_hardware`` tool (``loop_setup.hardware_attached``
            then withholds the binding), or never as an ambient child. Any ambient child keeps
            :attr:`approval_exempt` False.
        name: human-readable source identifier.
    """

    def __init__(
        self,
        children: list[Any],
        *,
        ambient: list[Any] | None = None,
        name: str = "composite",
    ) -> None:
        children = list(children)
        if not children:
            raise ValueError("CompositePerceptSource requires at least one child source")
        self._children = children
        self._name = name
        # Identity set — sources are not guaranteed hashable-by-value, and we
        # want "is this the same object" semantics, which default object hashing
        # (by id) gives us.
        self._ambient = set(ambient or [])
        for a in self._ambient:
            if not any(a is c for c in self._children):
                raise ValueError("ambient source is not one of the children")

        # Fail fast on ambiguous injection/lifecycle routing (single-implementer
        # assumption). Resolved once at construction; call sites just look up.
        self._injectors: dict[str, Any] = {}
        for method in _INJECTION_METHODS:
            impls = [c for c in self._children if callable(getattr(c, method, None))]
            if len(impls) > 1:
                raise CompositeRoutingError(
                    f"{len(impls)} children implement {method!r}; a composite is a "
                    "dumb multiplexer and cannot disambiguate — addressed routing "
                    "is the thalamic coordinator's job (see thalamus_relay_design_pass.md)"
                )
            if impls:
                self._injectors[method] = impls[0]

        # A composite is turn-based iff exactly one child is (its turns are the world's turns; a
        # live sensor channel beside it is not a turn). Exposed only then, so the experience-clock
        # driver's duck-typed probe sees a real-time world otherwise. Two turn sources are ambiguous.
        turn_sources = [c for c in self._children if callable(getattr(c, "experience_turns", None))]
        if len(turn_sources) > 1:
            raise CompositeRoutingError(
                f"{len(turn_sources)} children are turn-based worlds; the composite cannot say whose "
                "turns are the world's"
            )
        if turn_sources:
            self.experience_turns = turn_sources[0].experience_turns
            self.experience_us_per_turn = turn_sources[0].experience_us_per_turn

    # ------------------------------------------------------------------ core

    @property
    def name(self) -> str:
        return self._name

    @property
    def clean_sim(self) -> bool:
        """The sim-generated stamp (#1729), read-only: True only when every non-ambient child carries it. An ambient
        child (``build_audio_composite``'s DoA channel: azimuths, never text) does not decide it; with no non-ambient
        child it is False (fail-closed). The loop still withholds it when hardware stands behind the executor."""
        return self._every_non_ambient_child("clean_sim")

    @property
    def approval_exempt(self) -> bool:
        """The approval exemption (#1944, owner decision C2), read-only: every non-ambient child carries it AND the
        composite has NO ambient child. Owner rule 2026-12-11: a run with ``MAXIM_SIM_AUDIO_ORIENT`` on is never
        approval-exempt (its evidence is not clean either; its sim text still binds SIM), so the audio-orient composite is never exempt (its gating prompts refuse under ``--interactive false``, and
        its registry's ``request_interaction`` exemption is withdrawn); it still binds SIM (:attr:`clean_sim`)."""
        return not self._ambient and self._every_non_ambient_child("approval_exempt")

    def _every_non_ambient_child(self, stamp: str) -> bool:
        children = [c for c in self._children if not any(c is a for a in self._ambient)]
        return bool(children) and all(getattr(c, stamp, False) is True for c in children)

    @property
    def capabilities(self) -> set[str]:
        caps: set[str] = set()
        for c in self._children:
            caps |= set(getattr(c, "capabilities", set()))
        return caps

    def next_percept(self) -> Any | None:
        """First non-None percept in child order; None if all children idle."""
        for c in self._children:
            percept = c.next_percept()
            if percept is not None:
                return percept
        return None

    def is_exhausted(self) -> bool:
        """True iff every *gating* (non-ambient) child is exhausted.

        A composite of only ambient (perpetual-live) children never exhausts —
        it is a pure sensor stream with no scripted end.
        """
        gating = [c for c in self._children if c not in self._ambient]
        if not gating:
            return False
        return all(c.is_exhausted() for c in gating)

    # -------------------------------------------------------------- fan-out

    def advance_step(self) -> None:
        """Broadcast the per-tick step advance to every child that supports it."""
        for c in self._children:
            method = getattr(c, "advance_step", None)
            if callable(method):
                method()

    def note_parked(self) -> None:
        """Forward the loop's park mark to every child that records it (the bridge's ``ConversationalSource``), so
        a turn under the audio-orient composite can still read ``settled`` (B4 prereq 4, code review NIT)."""
        for c in self._children:
            method = getattr(c, "note_parked", None)
            if callable(method):
                method()

    def parked_at(self) -> float | None:
        """The latest park any child recorded, or ``None``."""
        marks = [m() for c in self._children if callable(m := getattr(c, "parked_at", None))]
        return max((t for t in marks if t is not None), default=None)

    def has_pending(self) -> bool:
        """True if any child (definitely or possibly) has a percept queued.

        A child without ``has_pending`` is treated as possibly-pending (``True``),
        matching the agent loop's own ``getattr(src, "has_pending", lambda: True)``
        default — a live sensor may always produce a reading.
        """
        return any(getattr(c, "has_pending", lambda: True)() for c in self._children)

    # ------------------------------------------------- injection / lifecycle

    def inject_cli(
        self,
        text: str,
        salience: float = 0.8,
        novelty: float = 0.7,
        *,
        origin: Any = None,
    ) -> None:
        # ``origin`` (#1944) is forwarded only when set: a child without the keyword keeps its call unchanged while
        # origin is None, and raises TypeError once it is set (never a silently dropped origin)
        extra: dict[str, Any] = {"origin": origin} if origin is not None else {}
        self._route("inject_cli", text, salience=salience, novelty=novelty, **extra)

    def inject_typed_line(self, text: str, salience: float = 0.8, novelty: float = 0.7) -> None:
        """``ConversationalSource.inject_typed_line`` (#1342 item 2), routed to the child that implements it."""
        self._route("inject_typed_line", text, salience=salience, novelty=novelty)

    def inject_pain(self, *args: Any, **kwargs: Any) -> None:
        self._route("inject_pain", *args, **kwargs)

    def finish(self) -> None:
        self._route("finish")

    def _route(self, method: str, *args: Any, **kwargs: Any) -> Any:
        target = self._injectors.get(method)
        if target is None:
            raise CompositeRoutingError(f"no child implements {method!r}; composite {self._name!r} cannot route it")
        return getattr(target, method)(*args, **kwargs)
