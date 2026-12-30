"""What still reached a cloud model although it is private: code under a safety review, the names of what the camera
sees, and remembered text inside a result whose tool is not private."""

from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any

import pytest

from maxim.agents.fear_agent import FearAgent
from maxim.models.language.config import LLMConfig
from maxim.models.language.router import LLMRouter
from maxim.utils.call_identity import CallRole
from maxim.utils.cloud_redaction import CloudRedactionFilter, self_hosted_only, self_hosted_only_active
from maxim.utils.command_text import frame_marks, may_hold_private_text
from maxim.utils.content_safety import (
    frame_tool_output,
    cut_beside_frames,
    holds_classed_frame,
    holds_secret_frame,
    split_classed_frames,
    without_classed_frames,
)
from maxim.utils.input_source import InputSource
from maxim.utils.prompt_text import frame_external

M = "LEAKMARK"
WITHHELD = ("standard", "strict")


def _sent(user: str, policy: str = "standard", system: str = "") -> str:
    result = CloudRedactionFilter.from_config(global_cfg={"policy": policy}).redact(system, user)
    return result.system + "\n" + result.user


# ── the safety review ──────────────────────────────────────────────────────────────────────────────────────────────

CLOUD = {"type": "anthropic", "enabled": True, "model": "claude-x"}
SELF_HOSTED = {
    "type": "openai",
    "enabled": True,
    "model": "local",
    "base_url": "http://127.0.0.1:9/v1",
    "allow_local_endpoints": True,
}
# On another machine: a proxy may carry it, while a loopback address is always dialled direct.
ON_THE_LAN = {**SELF_HOSTED, "base_url": "http://10.0.0.5:9/v1"}


def _router(monkeypatch, **providers: dict[str, Any]) -> tuple[LLMRouter, list[tuple[str, str]]]:
    """A real router whose backends record what they are sent, as ``(provider, prompt)``."""
    calls: list[tuple[str, str]] = []
    router = LLMRouter(LLMConfig(enabled=True, cloud_enabled=True))
    router._providers = dict(providers)
    router._cloud_allowed = True

    def _backend(key: str) -> Any:
        def _complete(*sent: Any, **named: Any) -> tuple[str, dict[str, Any]]:
            calls.append((key, f"{sent} {named}"))
            return '{"findings": []}', {}

        return SimpleNamespace(complete_with_usage=_complete, complete=lambda *a, **k: _complete(*a, **k)[0])

    monkeypatch.setattr(router, "_get_backend_for_provider", _backend)
    monkeypatch.setattr(router, "_get_backend", lambda: None)
    monkeypatch.setattr(router, "_check_provider_budget", lambda **_: "ok")
    monkeypatch.setattr(router, "_provider_order", lambda: list(providers))
    return router, calls


CODE = f"import subprocess\n# {M}\n"


def test_a_review_is_never_sent_to_a_cloud_model(monkeypatch, caplog) -> None:
    router, calls = _router(monkeypatch, cloud=CLOUD)
    router.generate_json("ordinary request")
    assert [key for key, _ in calls] == ["cloud"], "the router does reach its cloud model for anything else"
    calls.clear()
    agent = FearAgent(llm=router, role=CallRole.AGENT)
    with caplog.at_level(logging.WARNING, logger="maxim.agents.fear_agent"):
        first, second = agent.review_code(CODE), agent.review_code(CODE)
    assert calls == []
    assert first.findings and second.findings, "the patterns still decide"
    assert caplog.text.count("no self-hosted model qualifies") == 1


def test_a_review_goes_to_the_self_hosted_model_behind_a_cloud_one(monkeypatch) -> None:
    router, calls = _router(monkeypatch, cloud=CLOUD, local=SELF_HOSTED)
    FearAgent(llm=router, role=CallRole.AGENT).review_code(CODE)
    assert [key for key, _ in calls] == ["local"] and M in calls[0][1]
    assert not self_hosted_only_active()


def test_a_review_does_not_fall_back_to_the_cloud(monkeypatch) -> None:
    """The self-hosted model is resting after a failure: the review goes nowhere rather than to the cloud one."""
    router, calls = _router(monkeypatch, local=SELF_HOSTED, cloud=CLOUD)
    router._provider_states["local"] = SimpleNamespace(backoff_until=float("inf"))
    assert FearAgent(llm=router, role=CallRole.AGENT).review_code(CODE).findings
    assert calls == []


def test_the_candidate_list_drops_a_cloud_provider(monkeypatch) -> None:
    router, _ = _router(monkeypatch, cloud=CLOUD, local=SELF_HOSTED)
    assert router._candidate_providers(1, 1, 0.0)[0] == ["cloud", "local"]
    with self_hosted_only():
        assert router._candidate_providers(1, 1, 0.0)[0] == ["local"]


@pytest.mark.parametrize(
    "provider",
    [
        {**CLOUD, "allow_local_endpoints": True},
        {**CLOUD, "allow_local_endpoints": True, "base_url": "http://127.0.0.1:9"},
        {**SELF_HOSTED, "base_url": ""},
        {**SELF_HOSTED, "base_url": "https://api.example.com/v1"},
        {**SELF_HOSTED, "base_url": "https://8.8.8.8/v1"},
        {**SELF_HOSTED, "allow_local_endpoints": False},
    ],
)
def test_a_wrong_flag_does_not_make_a_provider_self_hosted(monkeypatch, provider: dict[str, Any]) -> None:
    router, calls = _router(monkeypatch, odd=provider)
    assert not router.has_self_hosted_provider()
    with self_hosted_only():
        router.generate_json(M)
    assert calls == []


@pytest.mark.parametrize("provider", [{"type": "maxim_peer"}, {**SELF_HOSTED, "base_url": "https://10.0.0.5/v1"}])
def test_a_peer_and_a_private_address_are_self_hosted(monkeypatch, provider: dict[str, Any]) -> None:
    assert _router(monkeypatch, one=provider)[0].has_self_hosted_provider()


def test_a_proxy_turned_off_later_still_carries_a_client_built_with_it(monkeypatch) -> None:
    """The backend keeps its client, and the client keeps the proxy it was built with."""
    from maxim.utils import http as _http

    settings = {"http": "http://proxy:3128"}
    monkeypatch.setattr("httpx._utils.getproxies", lambda: dict(settings))
    router, _ = _router(monkeypatch, local=ON_THE_LAN)
    url = ON_THE_LAN["base_url"]
    with _http.address_checked_client("private", timeout=1.0, base_url=url, strict=True):
        settings.clear()
        assert router.has_self_hosted_provider(), "a strict client took no proxy"
    settings["http"] = "http://proxy:3128"
    with _http.address_checked_client("private", timeout=1.0, base_url=url) as client:
        settings.clear()
        pool = client._transport_for_url(_http.httpx.URL(url))._pool
        assert "Proxy" in type(pool).__name__
        assert not router.has_self_hosted_provider()


_ON, _OFF = {"http": "http://proxy:3128"}, {}


@pytest.mark.parametrize("seen", [[_OFF, _ON, _ON], [_ON, _ON, _OFF]], ids=["turned on", "turned off"])
def test_a_proxy_changed_while_a_client_is_built_still_carries_it(seen, monkeypatch) -> None:
    """The settings are read before the build, by the build, and after it."""
    from maxim.utils import http as _http

    reads = list(seen)
    monkeypatch.setattr("httpx._utils.getproxies", lambda: reads.pop(0) if reads else _OFF)
    url = ON_THE_LAN["base_url"]
    with _http.address_checked_client("private", timeout=1.0, base_url=url) as client:
        assert not reads
        assert "Proxy" in type(client._transport_for_url(_http.httpx.URL(url))._pool).__name__
    router, _ = _router(monkeypatch, local=ON_THE_LAN)
    assert not router.has_self_hosted_provider()


_MAC = {"http": "http://proxy:3128", "https": "http://proxy:3128"}


@pytest.mark.parametrize(
    "url,no_proxy,system,private",
    [
        ("http://box.local:8100/v1", None, {}, True),
        ("http://box.local:8100/v1", None, _MAC, False),
        ("http://10.0.0.5:8100/v1", None, _MAC, False),
        ("http://box.local:8100/v1", "box.local", _MAC, True),
        ("http://10.0.0.5:8100/v1", "10.0.0.5:8100", _MAC, True),
        ("http://10.0.0.5:8100/v1", "*", _MAC, True),
        ("http://localhost:8/v1", ".localhost", _MAC, True),
        ("http://a.localhost:8/v1", "localhost", _MAC, True),
        ("http://box:1/v1", ".box", _MAC, False),
        ("http://10.0.0.5:8100/v1", "HTTP://", _MAC, False),
        ("https://10.0.0.5/v1", None, _MAC, False),
        ("https://10.0.0.5/v1", None, {}, True),
        ("http://10.0.0.5/v1", None, {"all": "http://proxy:3128"}, False),
    ],
)
def test_a_server_a_proxy_carries_is_not_self_hosted(url, no_proxy, system, private, monkeypatch) -> None:
    """The verdict is the client's own routing, compared with the client: ``urllib``'s bypass rules (all bypassed here,
    as a macOS exception list may) are not the ones it follows."""
    from maxim.utils import http as _http

    proxies = {**system, **({"no": no_proxy} if no_proxy else {})}
    monkeypatch.setattr("urllib.request.getproxies", lambda: proxies)
    monkeypatch.setattr("httpx._utils.getproxies", lambda: proxies)
    monkeypatch.setattr("urllib.request.proxy_bypass", lambda host: True)
    with _http.address_checked_client("private", timeout=1.0, base_url=url) as client:
        pool = getattr(client._transport_for_url(_http.httpx.URL(url)), "_pool", None)
        assert ("Proxy" not in type(pool).__name__) is private
    monkeypatch.setattr(_http, "_sdk_client_proxy_maps", set())  # the verdict from the settings alone
    router, _ = _router(monkeypatch, local={**SELF_HOSTED, "base_url": url})
    assert router.has_self_hosted_provider() is private
    strict, _ = _router(monkeypatch, local={**SELF_HOSTED, "base_url": url, "strict_address_check": True})
    assert strict.has_self_hosted_provider()


PEER = {"type": "maxim_peer", "enabled": True, "model": "m", "api_key": "k", "allow_local_endpoints": True}


@pytest.mark.parametrize(
    ("url", "system", "extra", "private"),
    [
        ("http://10.0.0.5:8099/v1", _MAC, {}, False),
        ("HTTP://box.local:8099/v1", _MAC, {}, False),
        ("http://10.0.0.5:8099/v1", {**_MAC, "no": "10.0.0.5"}, {}, True),
        ("http://10.0.0.5:8099/v1", {}, {}, True),
        ("http://10.0.0.5:8099/v1", {"https": "http://proxy:3128"}, {}, True),
        ("http://10.0.0.5:8099/v1", _MAC, {"strict_address_check": True}, True),
        ("http://127.0.0.1:8099/v1", _MAC, {}, True),
        ("https://leader.example/v1", _MAC, {}, True),  # tunnelled through the proxy unread
    ],
)
@pytest.mark.parametrize("kind", ["maxim_peer", "maxim-peer"])
def test_a_cleartext_peer_a_proxy_carries_gets_no_review(kind, url, system, extra, private, monkeypatch) -> None:
    monkeypatch.setattr("httpx._utils.getproxies", lambda: dict(system))
    peer = {**PEER, "type": kind, "base_url": url, **extra}
    router, calls = _router(monkeypatch, leader=peer)
    FearAgent(llm=router, role=CallRole.AGENT).review_code(CODE)
    assert bool(calls) is private
    calls.clear()
    router.generate_json("ordinary request")
    assert calls, "every other call still goes to the leader"


def test_an_in_process_model_needs_no_address(monkeypatch) -> None:
    """Whatever a leftover ``base_url`` on its entry says: nothing is sent anywhere."""
    monkeypatch.setattr("httpx._utils.getproxies", lambda: dict(_MAC))
    entry = {"type": "llama_cpp", "enabled": True, "model": "m", "base_url": "http://10.0.0.5:8099/v1"}
    router, _ = _router(monkeypatch, local=entry)
    assert router.has_self_hosted_provider()


@pytest.mark.parametrize(("built_with", "now"), [(_ON, _OFF), (_OFF, _ON), (_OFF, _OFF)])
def test_a_peers_built_client_is_asked_for_its_own_proxy(built_with, now, monkeypatch) -> None:
    """The peer backend's client is built once and keeps its proxy; the verdict reads that client, and the settings
    the next one would be built with."""
    from maxim.models.language.maxim_peer_backend import _MaximPeerBackend
    from maxim.utils import http as _http

    settings = dict(built_with)
    monkeypatch.setattr("httpx._utils.getproxies", lambda: dict(settings))
    monkeypatch.setattr(_http, "_registry", _http._EndpointRegistry())
    peer = {**PEER, "base_url": "http://10.0.0.5:8099/v1"}
    backend = _MaximPeerBackend(LLMConfig(enabled=True, providers={"leader": peer}), provider_key="leader")
    assert backend._ensure_endpoint_registered()
    client = _http._registry.get_client(backend._endpoint_name)
    assert not client.follow_redirects
    settings.clear()
    settings.update(now)
    router, _ = _router(monkeypatch, leader=peer)
    elsewhere, _ = _router(monkeypatch, leader={**peer, "base_url": "http://10.0.0.6:8099/v1"})
    try:
        assert router.has_self_hosted_provider() is not bool(built_with or now)
        assert elsewhere.has_self_hosted_provider() is not bool(now), (
            "another server's client says nothing about this one"
        )
    finally:
        _http._registry.close_all()


def test_the_warning_names_no_proxy(monkeypatch, caplog) -> None:
    monkeypatch.setattr("httpx._utils.getproxies", lambda: dict(_MAC))
    router, _ = _router(monkeypatch, leader={**PEER, "base_url": "http://10.0.0.5:8099/v1"})
    with caplog.at_level(logging.WARNING, logger="maxim.agents.fear_agent"):
        FearAgent(llm=router, role=CallRole.AGENT).review_code(CODE)
    assert "NO_PROXY" in caplog.text


def test_proxy_settings_that_cannot_be_read_count_as_a_proxy(monkeypatch) -> None:
    def _broken() -> dict[str, str]:
        raise OSError("no settings")

    monkeypatch.setattr("httpx._utils.getproxies", _broken)
    router, _ = _router(monkeypatch, local=ON_THE_LAN)
    assert not router.has_self_hosted_provider()


def test_a_blocked_budget_still_reaches_the_self_hosted_model(monkeypatch) -> None:
    router, _ = _router(monkeypatch, cloud=CLOUD, local=SELF_HOSTED)
    monkeypatch.setattr(router, "_budget_status", lambda now: ("blocked", {}))
    assert router._candidate_providers(1, 1, 0.0)[0] == ["local"]


def test_a_model_that_cannot_answer_leaves_the_patterns() -> None:
    def _raise() -> bool:
        raise RuntimeError("gone")

    llm = SimpleNamespace(has_self_hosted_provider=_raise)
    assert FearAgent(llm=llm, role=CallRole.AGENT).review_code(CODE).findings  # type: ignore[arg-type]


def test_the_dispatch_itself_refuses_a_cloud_provider(monkeypatch) -> None:
    """The second check, for a candidate list that ever names one."""
    router, calls = _router(monkeypatch, cloud=CLOUD)
    monkeypatch.setattr(router, "_candidate_providers", lambda *a: (["cloud"], "normal", {}))
    with self_hosted_only():
        assert router.generate_json(M) is None
    assert calls == []


def test_a_wrapped_model_is_reviewed_inside_the_scope() -> None:
    """A model object that cannot say what it is backed by: the scope still reaches whatever router it calls."""
    seen: list[bool] = []

    class _LLM:
        def generate_json(self, prompt: str, **_: Any) -> dict[str, Any]:
            seen.append(self_hosted_only_active())
            return {"findings": []}

    FearAgent(llm=_LLM(), role=CallRole.AGENT).review_code(CODE)  # type: ignore[arg-type]
    assert seen == [True]


# ── what the camera sees ───────────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("tool", "found"),
    [
        ("focus_interests", {"focused": True, "target_class": M}),
        ("novelty_track", {"best_class": M, "novelty_rankings": [{"class_name": M}]}),
        ("scene_summary", {"salient_objects": [{"label": M}]}),
    ],
)
def test_what_a_look_found_is_withheld(tool: str, found: dict[str, Any]) -> None:
    """The names in ``=== Current Observation ===`` are pinned in ``test_cloud_redaction_sections.py``."""
    prompt = _prompt(tool, found)
    assert M not in _sent(prompt) and M in _sent(prompt, "relaxed")


_TRACKED = {"tracked": True, "target_u": 320, "target_v": 240, "is_person": True, "duration_s": 0.5}
_NO_TARGET = {"skipped": True, "reason": "no_target"}


@pytest.mark.parametrize("policy", ["standard", "strict"])
@pytest.mark.parametrize("output", [_TRACKED, _NO_TARGET], ids=["tracked", "no-target"])
def test_whether_track_target_found_a_person_is_withheld(policy: str, output: dict[str, Any]) -> None:
    """``is_person`` says whether a person is in front of the robot, and with ``target_class="person"`` so do
    ``tracked`` and ``no_target`` (#2077): the whole result is private, like the other camera tools'."""
    sent = _sent(_prompt("track_target", output), policy)
    assert all(word not in sent for word in ("is_person", "tracked", "no_target"))


@pytest.mark.parametrize("output", [_TRACKED, _NO_TARGET], ids=["tracked", "no-target"])
def test_track_target_results_reach_a_model_under_relaxed(output: dict[str, Any]) -> None:
    sent = _sent(_prompt("track_target", output), "relaxed")
    assert ("is_person" if output is _TRACKED else "no_target") in sent


def test_no_camera_tool_logs_whether_its_target_is_a_person() -> None:
    """``log_agentic`` lines are kept on disk; the class that makes a result private stays out of them (#2077 review).
    Every dict key and keyword anywhere inside a ``log_agentic`` call counts, nested ones included. A dict built
    elsewhere and passed by name is out of a source check's reach."""
    import ast
    from pathlib import Path

    import maxim.tools.reachy as reachy

    tree = ast.parse(Path(reachy.__file__).read_text(encoding="utf-8"))
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and getattr(node.func, "id", getattr(node.func, "attr", None)) == "log_agentic"
    ]
    logged: set[str] = set()
    for call in calls:
        for node in ast.walk(call):
            if isinstance(node, ast.Dict):
                logged |= {k.value for k in node.keys if isinstance(k, ast.Constant) and isinstance(k.value, str)}
            elif isinstance(node, ast.keyword) and node.arg:
                logged.add(node.arg)
    assert calls and "target_u" in logged  # the scan reads the calls
    assert "is_person" not in logged


# ── remembered text in an open result ──────────────────────────────────────────────────────────────────────────────


def _prompt(tool: str, output: Any, limit: int = 3000) -> str:
    """The follow-up prompt for *output*, through the dispatch's own steps."""
    from maxim.runtime.tool_dispatch import _followup_result_text, _tool_followup
    from maxim.turn.followup import build_followup_prompt, followup_view

    executor = SimpleNamespace(registry=SimpleNamespace(get=lambda name: SimpleNamespace(name=name)))
    proposal = SimpleNamespace(triggering_input="look", triggering_input_origin=InputSource.OPERATOR)
    text = _followup_result_text(tool, output, None, limit)
    followup = _tool_followup(executor, tool, text, proposal, "process", "active", output=output)
    return build_followup_prompt(followup_view(followup))


def _examined(tool: str = "read_file", scene: str = "The door is red. It rains.") -> dict[str, Any]:
    from maxim.tools.narrative import ExamineTool

    memory = SimpleNamespace(
        id="m1", tool_name=tool, input_text="", matching=f"The door code is {M}.", texts=[f"door {M}"]
    )
    examine = ExamineTool.__new__(ExamineTool)
    examine._bridge = SimpleNamespace(percept_source=SimpleNamespace(_transcript_percepts=[{"content": scene}]))
    examine._hippocampus = SimpleNamespace(search_by_content=lambda *a, **k: [memory], activate=lambda *a, **k: None)
    return examine.execute(target="door").output


@pytest.fixture()
def _matching(monkeypatch):
    from maxim.memory.hippocampus import Hippocampus

    monkeypatch.setattr(Hippocampus, "memory_texts", staticmethod(lambda m: m.texts))
    monkeypatch.setattr(Hippocampus, "matching_sentence", staticmethod(lambda m, target: m.matching))


def test_examine_keeps_the_scene_and_withholds_the_memory(_matching) -> None:
    prompt = _prompt("examine", _examined())
    assert M in prompt and "The door is red." in prompt
    for policy in WITHHELD:
        sent = _sent(prompt, policy)
        assert M not in sent and "The door is red." in sent
        assert "=== Instructions ===" in sent
    assert M in _sent(prompt, "relaxed")


def _acted(tool: str, output: str, said: str = "") -> Any:
    return SimpleNamespace(
        tool_name=tool, result_success=True, blocked=False, result_output=output, utterance=said, block_reason=""
    )


def test_the_narrator_keeps_the_open_actions_and_loses_the_private_ones() -> None:
    from maxim.simulation.tools import _action_summary

    actions = [_acted("move", "walked north"), _acted("read_file", M), _acted("respond", "sent", "hello there")]
    output = {"total_actions": 3, "actions": [_action_summary(a) for a in actions]}
    prompt = _prompt("observe_actions", output)
    assert M in prompt
    for policy in WITHHELD:
        sent = _sent(prompt, policy)
        assert M not in sent and "walked north" in sent and "hello there" in sent
    assert M in _sent(prompt, "relaxed")


def test_a_cut_result_does_not_uncover_what_it_cut() -> None:
    output = {"actions": [{"output": frame_external("read_file", M * 50, private=True)}]}
    for limit in range(20, 400, 7):
        assert M not in _sent(_prompt("observe_actions", output, limit)), limit


def test_the_roundup_prompt_withholds_a_private_tools_outcome() -> None:
    from maxim.simulation import report

    links = [
        {"event": "tool:read_file", "outcome": f"success:{M}", "confidence": 0.9, "observations": 3},
        {"event": "tool:move", "outcome": "success:moved", "confidence": 0.9, "observations": 3},
    ]

    class _Report:
        aut_nac_summary = {"top_links": links}
        tool_usage: dict[str, int] = {}
        response_texts: list[str] = []
        cost_usd = 0

        def __getattr__(self, name: str) -> str:
            return "x"

    prompt = report._build_roundup_prompt(_Report())  # type: ignore[arg-type]
    for policy in WITHHELD:
        assert M not in _sent(prompt, policy) and "success:moved" in _sent(prompt, policy)
    assert M in _sent(prompt, "relaxed")


def test_a_trace_is_private() -> None:
    """It writes out concept names (``ProvenanceRef("atl", …)``), learned links and reasoning."""
    trace = f"**encoding** → stored\n  - `atl:1` {M} (object)"
    assert M not in _sent(_prompt("explain", trace)) and M in _sent(_prompt("explain", trace), "relaxed")


@pytest.mark.parametrize("policy", ["relaxed", *WITHHELD])
def test_a_commands_part_does_not_hide_the_rest(policy: str, _matching) -> None:
    from maxim.simulation.tools import _action_summary

    actions = [_acted("move", "walked north"), _acted("bash", M), _acted("think", M), _acted("respond", "ok", "hello")]
    sent = _sent(_prompt("observe_actions", {"actions": [_action_summary(a) for a in actions]}), policy)
    assert M not in sent and "walked north" in sent and "hello" in sent
    sent = _sent(_prompt("examine", _examined(tool="think")), policy)
    assert M not in sent and "The door is red." in sent
    # A part the tool did not frame still gives the whole result its class.
    assert M not in _sent(_prompt("observe_actions", {"actions": [{"tool": "bash", "output": M}]}), policy)


@pytest.mark.parametrize("tool", ["observe_actions", "send_message"])
def test_the_narrator_loses_no_action_to_the_markers(tool: str) -> None:
    from maxim.runtime.tool_dispatch import _followup_result_text
    from maxim.simulation.tools import _action_summary

    raw = [{"tool": "read_file", "success": True, "output": f"file {i:02d} " + "x" * 70} for i in range(40)]
    shown = [_action_summary(_acted("read_file", str(a["output"]))) for a in raw]
    before = str({"actions": raw})[:3000].count("file ")
    text = _followup_result_text(tool, {"actions": shown}, None, 3000)
    assert text is not None and text.count("x" * 70) >= before - 1


def test_the_planners_prompt_withholds_a_private_tools_text() -> None:
    from maxim.planning.adaptive_planner import PlanningContext, _build_decomposition_prompt
    from maxim.planning.plan_document import _shown

    outcome = SimpleNamespace(
        predicted_outcome=M, predicted_valence=SimpleNamespace(value="negative"), confidence=0.9, predicted_delay=1.0
    )
    memory = SimpleNamespace(tool_name="read_file", outcome={"reflection": M})
    prompt = _build_decomposition_prompt(
        {"description": "ship", "tool_name": "read_file"},
        PlanningContext(reflections=[memory], all_outcomes=[outcome]),  # type: ignore[list-item]
        None,
    )
    assert prompt.count(M) == 2 and M not in _sent(prompt) and _sent(prompt, "relaxed").count(M) == 2
    assert M not in _sent(_shown(M, "read_file")) and M in _sent(_shown(M, "move"))


def test_a_tool_listing_withholds_a_private_tools_outcome() -> None:
    from maxim.decisions.causal_link import Valence
    from maxim.tools.discovery import SenseToolsTool

    link = SimpleNamespace(confidence=0.9, outcome_valence=Valence.NEGATIVE, outcome_signature=M)
    tool = SenseToolsTool.__new__(SenseToolsTool)
    tool._nac, tool._atl = SimpleNamespace(get_links_for_event=lambda event: [link]), None
    assert M not in _sent(tool._nac_annotation("read_file"))
    assert tool._nac_annotation("move") == f"caution: {M}"


def test_a_failure_reflection_withholds_a_private_tools_error() -> None:
    from maxim.bridges.tool_pain_bridge import ToolPainBridge

    def _asked(tool: str) -> str:
        prompts: list[str] = []
        bridge = SimpleNamespace(
            _last_reflection_time={},
            _REFLECTION_COOLDOWN_S=0,
            _llm=SimpleNamespace(generate=lambda prompt, **_: prompts.append(prompt)),
            role=CallRole.AGENT,
        )
        links = [SimpleNamespace(last_rpe=0.9, predicted_value=0.5)]
        ToolPainBridge._generate_reflection(bridge, links, {"tool_name": tool}, M, {"error": M})  # type: ignore[arg-type]
        return prompts[0]

    assert M not in _sent(_asked("read_file")) and _sent(_asked("read_file"), "relaxed").count(M) == 2
    assert _sent(_asked("move")).count(M) == 2


def test_the_log_line_for_a_result_with_a_private_part_shows_its_shape(monkeypatch) -> None:
    from maxim.runtime import tool_dispatch

    logged: list[Any] = []
    monkeypatch.setattr(tool_dispatch, "log_agentic", lambda *a, **k: logged.append(a))
    tool_dispatch.log_tool_result("examine", {"observation": frame_external("recalled_input", M, private=True)})
    tool_dispatch.log_tool_result("examine", {"observation": "a red door"})
    assert M not in str(logged[0]) and "a red door" in str(logged[1])


# ── the marks ──────────────────────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "tool", ["read_file", "sense_dragon", "memory_recall", "bash", "", None, "READ_FILE", "recall"]
)
def test_a_private_an_unclassified_and_an_unknown_tool_are_private(tool: Any) -> None:
    assert may_hold_private_text(tool)


@pytest.mark.parametrize("tool", ["move", "respond", "http_fetch", "energy_status"])
def test_an_open_tool_is_not(tool: str) -> None:
    assert frame_marks(tool) == {"secret": False, "private": False}


def test_reframing_keeps_the_strictest_class() -> None:
    private, secret = frame_external("a", "x", private=True), frame_external("a", "x", secret=True)
    assert " class=private " in frame_tool_output("move", private, external=False)
    assert holds_secret_frame(frame_tool_output("move", f"{private}\n{secret}", external=False))
    assert holds_secret_frame(frame_external("a", "x", secret=True, private=True))


def test_a_class_nothing_knows_is_withheld_under_every_policy() -> None:
    odd = frame_external("a", M, private=True).replace("class=private", "class=other")
    assert M not in _sent(odd, "relaxed") and holds_secret_frame(odd)


def test_splitting_takes_a_cut_or_forged_frame_whole() -> None:
    frame = frame_external("a", f"{M}1", private=True)
    head, _, tail = frame.split("\n")
    text = f"scene {frame} more {head}\n{M}2 the cut end"
    rest, parts = split_classed_frames(text)
    assert M not in rest + without_classed_frames(text) and "scene " in rest and " more " in rest
    assert parts[0] == ("a", f"{M}1", False) and f"{M}2" in parts[1][1]
    assert split_classed_frames("plain") == ("plain", []) and not holds_classed_frame("plain")
    twice = f"{head}\nx\n{tail}\n{M}\n{tail} open"
    assert M not in split_classed_frames(twice)[0], "a body runs to the LAST closer of its id"
    assert split_classed_frames(frame_external("a", M, secret=True))[1] == [("a", M, True)]


def test_a_cut_does_not_count_the_markers() -> None:
    frames = [frame_external("read_file", "x" * 80, private=True) for _ in range(10)]
    text = "".join(f"[{i}]{frame}" for i, frame in enumerate(frames))
    assert cut_beside_frames(text, 10 * 90) == text and len(text) > 1500
    assert cut_beside_frames(text, 100).count("[") == 2
    assert [cut_beside_frames("plain text", n) for n in (0, 5, 99)] == ["", "plain", "plain text"]
    for limit in range(0, 1000, 13):
        assert cut_beside_frames(text, limit) == text[: len(cut_beside_frames(text, limit))]

    forged = "<<TOOL_OUTPUT id=ab tool=x class=private " + "z" * 5000 + ">>" + "y" * 5000
    assert len(cut_beside_frames(forged, 100)) <= 300


_UNFINISHED = ["<<TOOL_OUTPUT id=ab tool=x ", "<</TOOL_OUTPUT id=ab ", "<<TOOL_OUTPUT id=ab tool=x class=private "]


@pytest.mark.parametrize("policy", ["relaxed", *WITHHELD])
@pytest.mark.parametrize("odd", _UNFINISHED)
def test_an_unfinished_marker_beside_a_frame_cannot_hide_its_class(
    odd: str, policy: str, _matching, monkeypatch
) -> None:
    """The narrator reads one line of ``repr`` text, so a page's unfinished marker sits before the next real opener."""
    from maxim.runtime import tool_dispatch
    from maxim.simulation.tools import _action_summary

    actions = [_acted("http_fetch", f"Docs: {odd}"), _acted("respond", "ok", odd), _acted("bash", f"code {M}")]
    output = {"actions": [_action_summary(a) for a in actions]}
    logged: list[Any] = []
    monkeypatch.setattr(tool_dispatch, "log_agentic", lambda *a, **k: logged.append(a))
    for tool in ("observe_actions", "send_message", "extend_simulation", "spawn_sub_simulation"):
        assert M not in _sent(_prompt(tool, output), policy), tool
        tool_dispatch.log_tool_result(tool, output)
    assert _sent(_prompt("examine", _examined("bash", f"The door {odd}")), policy).count(M) == 0
    assert logged and M not in str(logged)


@pytest.mark.parametrize("odd", _UNFINISHED)
def test_the_filter_alone_reads_a_frame_after_an_unfinished_marker(odd: str) -> None:
    """Without the dispatch path's own guard (``class_marks_are_whole``) in front of it."""
    sent = _sent(f"OPENSCENE {odd}" + frame_external("bash", M, secret=True), "relaxed")
    assert M not in sent and "OPENSCENE" in sent


def test_a_broken_class_mark_withholds_the_whole_result() -> None:
    from maxim.utils.command_text import quotes_command_text

    whole = {"actions": [{"tool": "bash", "output": frame_external("bash", M, secret=True)}]}
    broken = {"actions": [{"tool": "x", "output": "<<TOOL_OUTPUT id=ab tool=x class=private "}, *whole["actions"]]}
    assert not quotes_command_text("observe_actions", whole) and quotes_command_text("observe_actions", broken)


def test_a_batched_and_an_aliased_result_are_cut_beside_their_markers() -> None:
    from maxim.runtime.tool_dispatch import _cut_result, _parallel_entry

    output = {"actions": [{"output": frame_external("read_file", "x" * 80, private=True)} for _ in range(40)]}
    executor = SimpleNamespace(registry=SimpleNamespace(get=lambda name: SimpleNamespace(name=name)))
    entry = _parallel_entry(executor, "observe_actions", {}, SimpleNamespace(success=True, output=output, error=None))
    assert len(entry["result"]) > 2000
    assert len(_cut_result("look", output, 2000)) > 2000 == len(_cut_result("read_file", output, 2000))


def test_a_frame_that_names_a_private_tool_needs_no_mark() -> None:
    frame = frame_external("read_file", M)
    assert M not in _sent(frame) and M in _sent(frame, "relaxed")
    assert M in _sent(frame_external("recalled_input", M))


def test_a_private_frame_in_the_system_message_is_withheld() -> None:
    assert M not in _sent("", system=frame_external("a", M, private=True))
