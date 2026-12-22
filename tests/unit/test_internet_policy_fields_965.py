"""#965: the internet policy fields that never reached the model are gone, and the policy summary says only what is enforced.

Owner decisions 2026-12-22: delete the dead fields end to end, as a breaking change (nothing ever read them, so
an embedder passing them gets a loud ``TypeError`` instead of a silent no-op), and fix ``summary()`` in the same PR.

What was dead (issue #965, parts 1 and 2):

- ``state.data["internet_policy_summary"]`` was read by the loop, but nothing in ``src/`` ever wrote it;
- ``state.data["internet_access"]`` was a launch snapshot that went stale when the agent lowered its session;
- both rode ``LLMRequest`` / ``StructuredContext`` / ``LLMWorker.submit_context`` into a prompt that never read
  them, and ``FallbackBehavior`` ignored its ``internet_access`` parameter.

The live on/off the tools enforce is read per request from ``live_internet_policy_getter`` (#832); nothing else
should carry a copy of it.

Part 3: ``InternetAccessPolicy.summary()`` (the startup log's line) said "Unsafe content checks active" though
search snippets are never checked, and left out the limits that are enforced.
"""

from __future__ import annotations

import ast
import dataclasses
import inspect
from pathlib import Path

import pytest

from maxim.agents.bus import StructuredContext
from maxim.agents.llm_fallback import FallbackBehavior
from maxim.agents.llm_types import LLMRequest
from maxim.agents.llm_worker import LLMWorker
from maxim.utils.internet_access import InternetAccessPolicy

_GATE = pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="#965 red gate: the dead internet-policy fields still exist, and summary() overstates",
)

_DEAD = {"internet_access", "internet_policy_summary"}
_SRC = Path(__file__).resolve().parents[2] / "src" / "maxim"


@_GATE
def test_an_llm_request_carries_no_internet_copy() -> None:
    names = {f.name for f in dataclasses.fields(LLMRequest)}
    assert not names & _DEAD, f"LLMRequest still has {sorted(names & _DEAD)}"


@_GATE
def test_the_structured_context_carries_no_internet_copy() -> None:
    names = {f.name for f in dataclasses.fields(StructuredContext)}
    assert not names & _DEAD, f"StructuredContext still has {sorted(names & _DEAD)}"


@_GATE
def test_submit_context_takes_no_internet_arguments() -> None:
    params = set(inspect.signature(LLMWorker.submit_context).parameters)
    assert not params & _DEAD, f"submit_context still takes {sorted(params & _DEAD)}"


@_GATE
def test_the_fallback_takes_no_internet_argument() -> None:
    for fn in (FallbackBehavior.get_fallback_action, FallbackBehavior.get_fallback_proposal):
        params = set(inspect.signature(fn).parameters)
        assert not params & _DEAD, f"{fn.__qualname__} still takes {sorted(params & _DEAD)}"


@_GATE
def test_the_loops_shared_submit_arguments_carry_no_internet_copy() -> None:
    from maxim.runtime.loop_external import planning_submit_shared_kwargs

    params = set(inspect.signature(planning_submit_shared_kwargs).parameters)
    assert not params & _DEAD, f"planning_submit_shared_kwargs still takes {sorted(params & _DEAD)}"


def _state_data_keys(tree: ast.AST) -> set[str]:
    """Every string key used on a ``<x>.data`` subscript or ``<x>.data.get(...)`` call in ``tree``."""
    keys: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Attribute)
            and node.value.attr == "data"
            and isinstance(node.slice, ast.Constant)
            and isinstance(node.slice.value, str)
        ):
            keys.add(node.slice.value)
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in ("get", "pop", "setdefault")
            and isinstance(node.func.value, ast.Attribute)
            and node.func.value.attr == "data"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            keys.add(node.args[0].value)
    return keys


@_GATE
def test_no_runtime_state_carries_an_internet_snapshot() -> None:
    """Neither key is written or read on any ``state.data`` in ``src/``: a snapshot of the on/off goes stale when
    the agent lowers its session (#1345), and the policy summary was never written at all."""
    hits = []
    for path in sorted(_SRC.rglob("*.py")):
        used = _state_data_keys(ast.parse(path.read_text(encoding="utf-8"))) & _DEAD
        if used:
            hits.append(f"{path.relative_to(_SRC)}: {sorted(used)}")
    assert not hits, "state.data still carries an internet copy: " + "; ".join(hits)


def test_the_state_key_scan_sees_both_access_forms() -> None:
    """The scan above must catch a subscript write and a ``.get`` read, or its silence proves nothing."""
    tree = ast.parse('state.data["internet_access"] = True\nx = state.data.get("internet_policy_summary", "")\n')
    assert _state_data_keys(tree) == _DEAD


@_GATE
def test_the_summary_scopes_the_unsafe_check_to_fetched_pages() -> None:
    text = InternetAccessPolicy().summary()
    assert "Unsafe content checks active" not in text
    assert "search snippets are not" in text, text


@_GATE
def test_the_summary_names_the_enforced_limits() -> None:
    policy = InternetAccessPolicy(max_fetch_bytes=2048, max_pages_per_minute=7, request_timeout_s=3.5)
    text = policy.summary()
    assert "2048 bytes per fetch" in text, text
    assert "7 requests per minute" in text, text
    assert "3.5 s" in text, text
    assert "private" in text.lower(), text


def test_the_summary_drops_a_rule_that_is_switched_off() -> None:
    text = InternetAccessPolicy(
        require_robots_ok=False, block_paywalled=False, unsafe_content_checks=False, block_private_ips=False
    ).summary()
    lowered = text.lower()
    for word in ("robots", "paywall", "unsafe", "private"):
        assert word not in lowered, f"{word!r} still claimed when off: {text}"
