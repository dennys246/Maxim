# environment/base.py
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict


class Environment(ABC):
    """
    Abstract environment interface.
    """

    @abstractmethod
    def reset(self) -> Dict[str, Any]:
        """
        Reset the environment to a clean state.
        Returns initial observation.
        """
        pass

    @abstractmethod
    def observe(self) -> Dict[str, Any]:
        """
        Return current observation of the environment.
        """
        pass

    @abstractmethod
    def step(self, event: Any) -> Dict[str, Any]:
        """
        Update environment state from an event (e.g., a tool result) and return an observation.

        In the agentic loop (``run_agentic_loop``) this follow-up is a tool's world result, not an input channel: its
        ``cli_input`` / ``cli_input_field`` are stripped before the merge, with one WARNING per environment type when
        the dropped text is truthy (``loop_perception.followup_without_input``, #1928); deliver a typed line through
        ``observe()`` instead. ``run_agent_loop`` still merges the follow-up unfiltered.
        """
        pass

    @abstractmethod
    def is_done(self) -> bool:
        """
        Signal terminal condition.
        """
        pass
