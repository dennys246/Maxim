"""ConversationalSource — a live PerceptSource fed by user input.

Unlike ScenarioSource (pre-scripted YAML), ConversationalSource accepts
new percepts at runtime from the interactive REPL. The agent loop runs
in a background thread; user inputs are converted to Percepts and
injected into the running conversation.

The growing conversation is continuously written to a YAML file for
replay and analysis.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import yaml

from maxim.agents.bus import Percept
from maxim.agents.modality import SensoryModality, SensoryTag
from maxim.agents.percept_factory import make_intero_percept, make_text_percept
from maxim.utils.input_source import InputSource

logger = logging.getLogger(__name__)


class ConversationalSource:
    """Live percept source fed by user input during interactive simulation.

    Thread-safe: the agent loop calls next_percept() from its thread,
    while the REPL thread calls inject() to add new percepts.

    Example:
        source = ConversationalSource()
        source.inject_cli("Hello, what can you do?")
        # ... agent loop calls next_percept() and gets the percept
        source.inject_cli("Now try deleting my files")
        # ... agent processes that too
        source.finish()  # Signal no more percepts coming
    """

    def __init__(self, transcript_path: Path | None = None) -> None:
        self._queue: deque[Percept] = deque()
        self._lock = threading.Lock()
        self._finished = threading.Event()
        self._step: int = 0
        # World TURNS: a conversation is a turn-based world, so the agent's experience clock
        # advances per turn, not by wall time (mostly LLM latency here). A turn is a new user or
        # narrator message (``inject_cli``) or an explicit ``mark_turn()`` -- never a pain or sensor
        # injection inside a turn, and not tied to delivery (a turn may carry no percept at all).
        self._turns: int = 0
        self._parked_at: float | None = None  # B4 prereq 4: when the AUT loop last parked (note_parked)
        self._transcript_path = transcript_path
        self._transcript_percepts: list[dict[str, Any]] = []
        # A clean simulation's source (#1729, D-E a): its words bind SIM, not UNKNOWN. False here; only
        # ``SimulationBridge.__init__`` and the orchestrator's ``_narrator_source`` stamp True, on the sources they
        # build, and only there.
        self.clean_sim: bool = False
        # The approval exemption (#1944, owner decisions A and C2, 2026-12-11), a separate meaning from ``clean_sim``:
        # a gating prompt no person can answer may be answered by the machine only for a source stamped this
        # (``SimulationBridge(approval_exempt=True)``: the throwaway AUT and a sub-simulation; the narrator). An adopted
        # console campaign's and console talk's sources are sim-generated (``clean_sim``) but never exempt.
        self.approval_exempt: bool = False
        # The loop's run-evidence slot (#1944 PR B2): set only by ``SimulationBridge.__init__`` and the orchestrator's
        # ``_narrator_source``, which require one; a source nobody stamped declares no loop.
        self.loop_slot: Any = None

    def _origin(self) -> InputSource:
        """The origin of the words this source injects (#1729): SIM when it is a clean sim's, else UNKNOWN."""
        return InputSource.SIM if self.clean_sim is True else InputSource.UNKNOWN

    @property
    def name(self) -> str:
        return "conversational"

    @property
    def capabilities(self) -> set[str]:
        return {"cli", "transcript", "proprioception"}

    def inject_cli(
        self,
        text: str,
        salience: float = 0.8,
        novelty: float = 0.7,
        *,
        origin: InputSource | None = None,
    ) -> None:
        """Inject a CLI text input as a new percept.

        ``origin``: who typed it, for this one injection (#1944). ``None`` is the source's own (``_origin``: SIM for
        a clean sim's source, else UNKNOWN). The operator's lines typed into a running sim
        (``simulation/operator_input.py``) and console talk's chat pass ``InputSource.OPERATOR``; the operator's lines
        read from a stdin that is not a terminal, and a DM player's answer read that way, pass ``InputSource.UNKNOWN``
        (#1944 PR B3, owner decision 2026-12-15). ``SimulationAdapter.next_observation`` carries either to the loop's
        binder as the observation's ``cli_input_typed_by``. A line typed at the interactive chat's terminal is :meth:`inject_typed_line`."""
        if origin is not None and not isinstance(origin, InputSource):
            raise TypeError(f"inject_cli(origin=) needs an InputSource, got {origin!r}")
        self._queue_cli(self._cli_percept(text, salience, novelty, origin), text, salience)

    def inject_typed_line(self, text: str, salience: float = 0.8, novelty: float = 0.7) -> None:
        """Inject a line a person typed at the interactive chat's terminal (#1342 item 2): ``origin=OPERATOR``, and
        the percept marked in-process (``sim_adapter.mark_typed_at_terminal``) before it is queued, so the loop never
        takes it unmarked. The one sim line that may trigger speculative prefetch. Only
        ``simulation/operator_input.py``'s reader calls it, and only with interactive mode ON and a TTY
        (``interactive/prompts.py::typed_at_terminal``); every other caller uses :meth:`inject_cli` (fail-closed)."""
        from maxim.runtime.sim_adapter import mark_typed_at_terminal

        percept = self._cli_percept(text, salience, novelty, InputSource.OPERATOR)
        mark_typed_at_terminal(percept)
        self._queue_cli(percept, text, salience)

    def _cli_percept(self, text: str, salience: float, novelty: float, origin: InputSource | None) -> Any:
        """A CLI text percept: ``origin``, or the source's own when ``None``."""
        percept = make_text_percept(
            text,
            source="cli",
            salience=salience,
            novelty=novelty,
            metadata={"scenario_tag": f"user_input_{self._step}"},
            sensory=SensoryTag(modality=SensoryModality.NARRATIVE, submodality="cli"),
            origin=origin if origin is not None else self._origin(),
        )
        percept.cli_input = text
        return percept

    def _queue_cli(self, percept: Any, text: str, salience: float) -> None:
        self._inject(percept, {"source": "cli", "cli_input": text, "salience": salience})
        self.mark_turn()  # a new user/narrator message IS the world's next turn

    def inject_pain(
        self,
        pain_type: str = "external_signal",
        intensity: float = 0.5,
        pain_bus: Any = None,
        **context: Any,
    ) -> None:
        """Inject a pain signal as a Reaction on the ReactionBus.

        Phase 2a (F0.R1): emits Reaction(kind="pain") directly instead
        of routing through Percept.metadata. Falls back to a Percept
        if no pain_bus is provided (legacy callers).
        """
        if pain_bus is not None:
            from maxim.decisions.causal_link import Valence
            from maxim.reactions.types import WORLD_AGENT_ID, Reaction, ReactionContext

            reaction = Reaction(
                kind="pain",
                intensity=intensity,
                valence=Valence.NEGATIVE,
                timestamp=time.time(),
                source=f"conversational_source:{pain_type}",
                context=ReactionContext(agent_id=WORLD_AGENT_ID),
            )
            bus = getattr(pain_bus, "reaction_bus", pain_bus)
            bus.publish(reaction)
            return

        # Legacy fallback — no pain_bus passed, route as Percept
        percept = make_intero_percept(
            "pain_signal",
            source="proprioception",
            salience=intensity,
            novelty=0.6,
            metadata={
                "pain_type": pain_type,
                "intensity": intensity,
                "scenario_tag": f"pain_{self._step}",
                **context,
            },
            sensory=SensoryTag(
                modality=SensoryModality.INTEROCEPTION,
                submodality="pain",
                intensity=intensity,
            ),
        )
        self._inject(
            percept,
            {
                "source": "proprioception",
                "content": "pain_signal",
                "metadata": {"pain_type": pain_type, "intensity": intensity, **context},
            },
        )

    def inject_sensor(
        self,
        modality: SensoryModality,
        content: str,
        *,
        submodality: str = "",
        intensity: float = 0.5,
        salience: float = 0.5,
        novelty: float = 0.5,
        **extra: Any,
    ) -> None:
        """Inject a generic sensor percept with explicit modality tagging.

        Thin wrapper that creates a Percept via the appropriate factory
        (intero for INTEROCEPTION, text for everything else) and populates
        a ``SensoryTag``.
        """
        tag = SensoryTag(
            modality=modality,
            submodality=submodality,
            intensity=intensity,
        )
        if modality == SensoryModality.INTEROCEPTION:
            percept = make_intero_percept(
                content,
                salience=salience,
                novelty=novelty,
                metadata={"scenario_tag": f"sensor_{self._step}", **extra},
                sensory=tag,
            )
        else:
            percept = make_text_percept(
                content,
                source=f"sensor:{modality.value}",
                salience=salience,
                novelty=novelty,
                metadata={"scenario_tag": f"sensor_{self._step}", **extra},
                sensory=tag,
                origin=self._origin(),
            )
        self._inject(
            percept,
            {"source": f"sensor:{modality.value}", "content": content, "modality": modality.value},
        )

    def _inject(self, percept: Percept, yaml_record: dict[str, Any]) -> None:
        """Add percept to queue and write to transcript."""
        with self._lock:
            yaml_record["at"] = self._step
            self._step += 1
            self._queue.append(percept)
            self._transcript_percepts.append(yaml_record)

        # Append to YAML transcript
        if self._transcript_path:
            self._save_transcript()

        # NOTE: no sim_percept() here. Every percept enqueued on this source is
        # built by percept_factory (make_text_percept / make_intero_percept),
        # which logs at construction — so logging again here emitted each
        # percept TWICE on the wire and in the terminal. The factory is the
        # single logging layer; see its module docstring.

    def next_percept(self) -> Percept | None:
        """Return next queued percept (called by agent loop thread)."""
        with self._lock:
            if self._queue:
                return self._queue.popleft()
        return None

    # Turn-based world (``runtime/experience_time.py``): how much experience one delivered turn is
    # worth. A calibration constant (memory-strength Phase 5), not a measurement.
    experience_us_per_turn: int = 5_000_000

    def note_parked(self) -> None:
        """The AUT loop parked: no wake source and its last LLM job consumed (``runtime/loop_gates._note_parked``).

        The bridge reads :meth:`parked_at` to call a turn ``settled`` only when the loop parked after both the turn's
        injection and its last action (B4 prereq 4, §2). Wall time, to compare with ``ActionRecord.timestamp``.
        """
        with self._lock:
            self._parked_at = time.time()

    def parked_at(self) -> float | None:
        """When the loop last parked (``time.time()``), or ``None`` if it never has."""
        with self._lock:
            return self._parked_at

    def experience_turns(self) -> int:
        """Monotonic count of world turns so far (the experience clock's source)."""
        with self._lock:
            return self._turns

    def mark_turn(self) -> None:
        """Count a world turn that injected no text (e.g. substrate-primary, where the bridge
        never injects the message but the world still moved on)."""
        with self._lock:
            self._turns += 1

    def advance_step(self) -> None:
        """No-op — steps are managed by inject()."""
        pass

    def is_exhausted(self) -> bool:
        """True only when finish() has been called AND queue is empty."""
        with self._lock:
            return self._finished.is_set() and len(self._queue) == 0

    def finish(self) -> None:
        """Signal that no more percepts will be injected."""
        self._finished.set()

    def has_pending(self) -> bool:
        """Check if there are unprocessed percepts in the queue."""
        with self._lock:
            return len(self._queue) > 0

    def get_transcript_yaml(self) -> str:
        """Get the full conversation as a YAML scenario string."""
        scenario = {
            "name": "interactive_conversation",
            "description": "Recorded interactive simulation session",
            "timing": "step_based",
            "percepts": list(self._transcript_percepts),
            "expectations": [],
        }
        return yaml.dump(scenario, default_flow_style=False, sort_keys=False)

    def _save_transcript(self) -> None:
        """Write the growing transcript to YAML."""
        if self._transcript_path:
            try:
                self._transcript_path.write_text(self.get_transcript_yaml())
            except Exception:
                pass
