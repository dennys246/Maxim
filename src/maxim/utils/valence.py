"""The outcome-valence enum, in a leaf module with no ``maxim`` imports (#1150).

``Valence`` classifies an outcome. NAc's causal links learn from it, and the shared dispatch path
(``runtime/tool_dispatch.py``) books with it. It lives here, not in ``decisions/causal_link.py``, so the
dispatch path can be imported without loading a bio package: B2 prerequisite 2, and the bare loop's
subprocess ``sys.modules`` guard (docs/plans/execute_and_learn_1150_approach.md). ``decisions.causal_link``
re-exports it, so every ``from maxim.decisions.causal_link import Valence`` gets the same class, and ``is``
comparisons and ``.value`` serialization are unchanged.
"""

from __future__ import annotations

from enum import Enum


class Valence(Enum):
    """Outcome quality classification."""

    POSITIVE = "positive"  # Goal achieved, user satisfied, success
    NEGATIVE = "negative"  # Error, failure, user frustrated
    NEUTRAL = "neutral"  # Expected outcome, no strong signal
    UNKNOWN = "unknown"  # Not yet classified


__all__ = ["Valence"]
