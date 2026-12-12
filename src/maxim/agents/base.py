from __future__ import annotations

import logging
from collections.abc import Iterable
from typing import Any

from maxim.utils.logging import warn


class Agent:
    """
    Minimal base class for "agents" that plug into Maxim loops.

    Design intent:
    - Keep `on_step()` lightweight (hot-loop safe).
    - Offload heavy work to background threads/processes if needed.
    """

    def __init__(self, name: str | None = None, *, enabled: bool = True) -> None:
        raw = str(name or "").strip()
        self.name = raw or type(self).__name__
        declared = getattr(self, "agent_name", None)
        declared_raw = str(declared or "").strip()
        self.agent_name = declared_raw or self.name
        self.enabled = bool(enabled)
        self.log = logging.getLogger(f"maxim.agent.{self.name}")

    def on_start(self, **kwargs: Any) -> None:
        return

    def on_stop(self, **kwargs: Any) -> None:
        return

    def on_step(self, **kwargs: Any) -> None:
        return

    def propose_intent(self, state: Any, memory: Any, **kwargs: Any) -> dict[str, Any] | None:
        return None

    def publish_arrival(self, state: Any, text: str, *, source: str, origin: Any, addressed: bool) -> str | None:
        """An input, handed over the moment it arrives (``loop_perception.take_user_input``). An agent with no
        memory pipeline has nothing to tell; ``PerceptionAgent`` / ``MaximAgent`` publish it to memory and return the id of
        the record it became. ``origin`` (the arrival's bound ``InputSource``, #1729) is a required keyword here as on
        Maxim's own agents: the dispatcher (``loop_perception._publish_arrival``) passes it to every override whose
        signature accepts it, so an embedder override written without it is still called, without it. ``addressed``
        (#1928, required) says whether the words address the agent; an override that does not accept it is called for
        addressed arrivals only, never handed a non-addressed (world) text."""
        return None


class AgentList:
    def __init__(self, agents: Iterable[Agent] | None = None) -> None:
        self.agents: list[Agent] = list(agents or [])
        self._started = False

    def add(self, agent: Agent) -> None:
        self.agents.append(agent)

    def get_by_agent_name(self, agent_name: str) -> Agent | None:
        needle = str(agent_name or "").strip().lower()
        if not needle:
            return None
        for agent in self.agents:
            key = str(getattr(agent, "agent_name", getattr(agent, "name", "")) or "").strip().lower()
            if key == needle:
                return agent
        return None

    def list_agent_names(self) -> list[str]:
        names: list[str] = []
        for agent in self.agents:
            key = str(getattr(agent, "agent_name", getattr(agent, "name", "")) or "").strip()
            if key:
                names.append(key)
        return sorted(set(names))

    def on_start(self, **kwargs: Any) -> None:
        if self._started:
            return
        self._started = True
        for agent in self.agents:
            if not getattr(agent, "enabled", True):
                continue
            try:
                agent.on_start(**kwargs)
            except Exception as e:
                warn("Agent %s.on_start failed: %s", getattr(agent, "name", type(agent).__name__), e)

    def on_stop(self, **kwargs: Any) -> None:
        for agent in self.agents:
            if not getattr(agent, "enabled", True):
                continue
            try:
                agent.on_stop(**kwargs)
            except Exception as e:
                warn("Agent %s.on_stop failed: %s", getattr(agent, "name", type(agent).__name__), e)

    def on_step(self, **kwargs: Any) -> None:
        for agent in self.agents:
            if not getattr(agent, "enabled", True):
                continue
            try:
                agent.on_step(**kwargs)
            except Exception as e:
                warn("Agent %s.on_step failed: %s", getattr(agent, "name", type(agent).__name__), e)


def as_agent_list(agents: Any) -> AgentList | None:
    if agents is None:
        return None
    if isinstance(agents, AgentList):
        return agents
    if isinstance(agents, Agent):
        return AgentList([agents])
    if isinstance(agents, (list, tuple)):
        return AgentList([a for a in agents if a is not None])
    raise TypeError(f"Unsupported agents type: {type(agents).__name__}")


def __getattr__(name: str) -> Any:
    """Backwards-compatibility: ``GoalAgent`` historically lived in this module. Resolved on access, not by a
    bottom-of-module import: ``goal_agent`` imports this module, so an eager re-export is a cycle that only the old
    eager ``maxim.agents`` init hid (#1315 step 0a)."""
    if name == "GoalAgent":
        from maxim.agents.goal_agent import GoalAgent

        return GoalAgent
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
