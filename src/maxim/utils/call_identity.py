"""Whose cognition an LLM call is, and who it is for (#1227): the dependency-free identity primitives.

Kept out of ``utils/http.py`` on purpose (#1227 review, architecture DNM-1): every component that thinks imports
``CallRole`` / ``role_scope`` to name its role, and the router claims the role on every dispatch, so these must not
pull the HTTP client (``httpx``) into the router's import closure, which the atonia observer's closed-closure gate
forbids (``tests/integration/test_advisor_gate.py::test_import_closure``). Standard library only.

- :class:`CallRole`: the closed set of roles (owner decision I3).
- :func:`role_scope`: a component binds its role around exactly ONE router call; the router claims the scope's
  by-reference token at its one dispatch entry (``LLMRouter._complete_text``), so a second dispatch under the same
  scope is ``unattributed`` (design: docs/plans/request_identity_1227_approach.md §3.2).
- :func:`dispatch_role`: the role claimed for the dispatch in progress.
- :func:`bound_agent_id`: the boundary-bound ``agent_id``, ``UNATTRIBUTED_AGENT_ID`` when none is bound: the one
  place that rule lives.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from enum import Enum
from typing import Any


class CallRole(str, Enum):
    """Whose cognition made an LLM call (#1227): bound by the COMPONENT that thinks, never by the thread that runs
    it or a request dict. A closed set (owner decision I3, 2026-11-29); a new member comes by PR."""

    AUT = "aut"  # the agent under test's own cognition: its planning worker, safety gate, imagination, sub-sim
    NARRATOR = "narrator"  # the world: narrator, scene manifest, DM, campaign runners, roundup (B0 decision D)
    NPC = "npc"  # an agent pool's NPC turn
    AGENT = "agent"  # a standalone agent's own cognition outside a simulation (console, robot, API)
    UNATTRIBUTED = "unattributed"  # no component bound a role: a B0b claim refuses on it, on any router


# The ``agent_id`` of a call no boundary bound: named, never blank (#1227).
UNATTRIBUTED_AGENT_ID = "unattributed"


class _RoleToken:
    """One :func:`role_scope` entry: the role, and whether a router dispatch has spent it. Shared BY REFERENCE: the
    router runs a dispatch in a ``copy_context()`` copy (its abandonable helper, the LLMWorker's executor), and a
    flag written to a contextvar there would never reach the scope's own context (design pass 5). So the claim is
    an atomic test-and-set on this object, under its own lock."""

    __slots__ = ("role", "_lock", "_claimed")

    def __init__(self, role: CallRole) -> None:
        self.role = role
        self._lock = threading.Lock()
        self._claimed = False

    def claim(self) -> bool:
        """True for the first dispatch under this scope, False for every later one."""
        with self._lock:
            if self._claimed:
                return False
            self._claimed = True
            return True


_current_role_token: ContextVar[_RoleToken | None] = ContextVar("maxim_call_role_token", default=None)
# The role the router claimed for the dispatch in progress: set at its one entry (``LLMRouter._complete_text``),
# BEFORE any context copy, so the copy carries the verdict and every count reads the same one.
_dispatch_role: ContextVar[CallRole | None] = ContextVar("maxim_dispatch_role", default=None)


@contextmanager
def role_scope(role: CallRole) -> Iterator[None]:
    """Bind whose cognition the ONE router call inside makes (#1227). Wrap exactly one router-call expression (or,
    at an allowlisted copy site, exactly ``ctx = contextvars.copy_context()``): a second dispatch under the same
    scope is counted ``unattributed``, so a scope around a helper or a loop refuses rather than lending its role.
    ``CallRole.UNATTRIBUTED`` binds too: an inner unattributed is never filled from an outer scope."""
    if not isinstance(role, CallRole):
        raise TypeError(f"role_scope: role must be a CallRole, got {role!r}")
    reset = _current_role_token.set(_RoleToken(role))
    try:
        yield
    finally:
        _current_role_token.reset(reset)


def claim_call_role() -> CallRole:
    """The router's per-dispatch claim (``LLMRouter._complete_text``): the bound scope's role the first time,
    ``unattributed`` when no scope is bound or this scope was already spent."""
    token = _current_role_token.get()
    if token is None or not token.claim():
        return CallRole.UNATTRIBUTED
    return token.role


def set_dispatch_role(role: CallRole) -> Any:
    """Bind the claimed role for the dispatch in progress; returns the reset token."""
    return _dispatch_role.set(role)


def reset_dispatch_role(token: Any) -> None:
    _dispatch_role.reset(token)


def dispatch_role() -> CallRole:
    """The role claimed for the dispatch in progress, ``unattributed`` outside one."""
    return _dispatch_role.get() or CallRole.UNATTRIBUTED


def bound_agent_id() -> str:
    """The boundary-bound ``agent_id`` (``utils/http.py``'s request context), ``UNATTRIBUTED_AGENT_ID`` when no
    boundary bound one. Imports ``utils.http`` lazily, so this module stays dependency-free at import."""
    from maxim.utils.http import current_context

    bound = current_context()
    return bound.agent_id if bound is not None and bound.agent_id else UNATTRIBUTED_AGENT_ID
