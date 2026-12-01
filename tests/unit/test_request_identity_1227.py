"""#1227 request identity: the spine's guards (docs/plans/request_identity_1227_approach.md §3.2, §3.4, §3.6, §3.7).

Every test drives a REAL ``LLMRouter`` (only the backend is a recording fake) and reads the per-identity counts from
``call_accounting.snapshot()``, keyed ``(role_value, agent_id)``, the record B0b reads.

The token's deletion controls (``TestRoleTokenDeletionControls``) swap ``call_identity.claim_call_role`` for two broken
claims and assert the red tests' own predicate turns false under each:

- a claim that never spends (``_claim_never_spends``): every red test goes red;
- a contextvar "claimed" flag in place of the shared token (``_claim_contextvar_flag``): only the per-call-copy
  helper goes red. The router claims at the top of ``_complete_text``, in the CALLER's context, so a helper that
  calls the router twice from one context (the unmarked-thread and the inline red tests) spends a flag as well as
  a token; the token is what holds when the role_scope's context is COPIED to each call (a fan-out helper, the
  LLMWorker's copy, a thread that inherits a context), which is the case pass 5 probed.

Deletion probes run on a copied tree, 2026-11-29 (spine 91c6207a): ``_RoleToken.claim`` never spending → the three
``TestRoleTokenRedTests`` helper tests red; ``claim_call_role`` on a contextvar flag → only
``test_helper_copying_the_context_per_call`` red; ``_run_request`` without its ``context_scope`` → three
``TestLLMWorkerIdentity`` tests red; ``_normalize_request_context`` letting the dict's ``agent_id`` win → three
``TestNormalizeRequestContext`` tests red.
"""

from __future__ import annotations

import contextvars
import dataclasses
import itertools
import threading
import time
from contextvars import ContextVar
from typing import Any

import pytest

from maxim.models.language import call_accounting
from maxim.utils import call_identity, http
from maxim.utils.call_identity import CallRole

UNATTR = ("unattributed", "unattributed")


# ─────────────────────────────── helpers ───────────────────────────────


class _RecordingBackend:
    """A structured backend recording each dispatch; answers valid planning JSON. ``complete`` is the warmup's
    no-``warmup``-method path (``LLMRouter._warm_default_backend``)."""

    requires_prompt_formatting = False

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []
        self.warm_calls = 0

    def complete_with_usage(self, *, system: str, user: str, **_k: Any) -> Any:
        import json

        from maxim.models.language.types import LLMResponse

        self.calls.append((system, user))
        answer = {"action": {"tool_name": "respond", "params": {"message": "ok"}}, "reasoning": "r", "confidence": 0.9}
        return LLMResponse(content=json.dumps(answer), input_tokens=1, output_tokens=1, model="m", provider="p")

    def complete(self, **_k: Any) -> str:
        self.warm_calls += 1
        return "ok"


def _router() -> tuple[Any, _RecordingBackend]:
    """A real ``LLMRouter`` with one self-hosted provider; only the backend is fake (the shape
    ``test_cloud_redaction_sections._router`` uses)."""
    from maxim.models.language.config import LLMConfig
    from maxim.models.language.router import LLMRouter

    provider: dict[str, Any] = {
        "type": "openai_compatible",
        "base_url": "https://example.invalid/v1",
        "model": "m",
        "pricing_required": False,
        "allow_local_endpoints": True,
    }
    cfg = dataclasses.replace(LLMConfig(), enabled=True, cloud_enabled=False, providers={"p": provider})
    router = LLMRouter(cfg)
    router._cloud_allowed = True
    backend = _RecordingBackend()
    router._backends["p"] = backend
    router._audit_logger.write = lambda _entry: None  # no audit file from a test
    router._cost_tracker.record = lambda **_k: 0.0  # no cost ledger from a test
    return router, backend


def _identities(router: Any) -> dict[tuple[str, str], dict[Any, int]]:
    return call_accounting.snapshot()[router.call_serial]["identities"]


def _started(router: Any) -> dict[tuple[str, str], int]:
    return {k: v["started"] for k, v in _identities(router).items() if v.get("started")}


def _ctx(agent_id: str | None, **kw: Any) -> http.RequestContext:
    return http.new_request_context(agent_id=agent_id, **kw)


def _in_fresh_thread(fn: Any) -> Any:
    """Run ``fn`` on a new thread (Python 3.12 starts a thread in an EMPTY context) and return its result, re-raising
    what it raised."""
    out: list[Any] = []

    def _run() -> None:
        try:
            out.append(("ok", fn()))
        except BaseException as e:  # re-raised on the test's thread
            out.append(("raised", e))

    t = threading.Thread(target=_run, name="test-fresh")
    t.start()
    t.join(30)
    assert out, "the thread did not finish"
    kind, value = out[0]
    if kind == "raised":
        raise value
    return value


# ─────────────────────── (a) the token's red tests ───────────────────────


def _helper_twice(router: Any) -> None:
    """A wrapped helper that calls the router twice: the shape the token refuses to lend one role to."""
    router.generate("first", max_tokens=8)
    router.generate("second", max_tokens=8)


def _helper_twice_per_call_copy(router: Any) -> None:
    """A fan-out helper: each call runs in its OWN copy of the caller's context (a pool, an abandonable shape, an
    inheriting thread). A flag written to a contextvar inside one copy never reaches the next."""
    contextvars.copy_context().run(router.generate, "first", max_tokens=8)
    contextvars.copy_context().run(router.generate, "second", max_tokens=8)


def _scenario_unmarked_thread() -> dict[tuple[str, str], int]:
    """(i) An unmarked thread: the router runs each call through ``_complete_text_abandonable``'s copy."""
    router, backend = _router()

    def _body() -> None:
        from maxim.utils.cancellation import abandons_on_stop

        assert not abandons_on_stop()
        with http.context_scope(_ctx("aut-a")):
            with call_identity.role_scope(CallRole.AUT):
                _helper_twice(router)

    _in_fresh_thread(_body)
    assert len(backend.calls) == 2
    return _started(router)


def _scenario_inline() -> dict[tuple[str, str], int]:
    """(ii) Under ``mark_abandons_on_stop``: the router dispatches inline, in the caller's context."""
    from maxim.utils.cancellation import mark_abandons_on_stop, reset_abandons_on_stop

    router, backend = _router()

    def _body() -> None:
        token = mark_abandons_on_stop()
        try:
            with http.context_scope(_ctx("aut-a")):
                with call_identity.role_scope(CallRole.AUT):
                    _helper_twice(router)
        finally:
            reset_abandons_on_stop(token)

    _in_fresh_thread(_body)
    assert len(backend.calls) == 2
    return _started(router)


def _scenario_per_call_copy() -> dict[tuple[str, str], int]:
    """(iii) The helper copies the scope's context per call: the case only a token shared by reference holds."""
    router, backend = _router()

    def _body() -> None:
        with http.context_scope(_ctx("aut-a")):
            with call_identity.role_scope(CallRole.AUT):
                _helper_twice_per_call_copy(router)

    _in_fresh_thread(_body)
    assert len(backend.calls) == 2
    return _started(router)


_EXPECTED_ONE_CLAIM = {("aut", "aut-a"): 1, ("unattributed", "aut-a"): 1}


class TestRoleTokenRedTests:
    """A ``role_scope`` around a helper that calls the router twice counts the first dispatch with the role and
    the second ``unattributed`` (note §3.2, pass 4 SF-2): the helper refuses rather than lending its role."""

    def test_unmarked_thread_abandonable_path(self):
        assert _scenario_unmarked_thread() == _EXPECTED_ONE_CLAIM

    def test_inline_under_mark_abandons_on_stop(self):
        assert _scenario_inline() == _EXPECTED_ONE_CLAIM

    def test_helper_copying_the_context_per_call(self):
        assert _scenario_per_call_copy() == _EXPECTED_ONE_CLAIM

    def test_inner_unattributed_scope_is_never_filled_from_an_outer_one(self):
        router, _ = _router()

        def _body() -> None:
            with http.context_scope(_ctx("aut-a")):
                with call_identity.role_scope(CallRole.NARRATOR):
                    with call_identity.role_scope(CallRole.UNATTRIBUTED):
                        router.generate("u", max_tokens=8)

        _in_fresh_thread(_body)
        assert _started(router) == {("unattributed", "aut-a"): 1}

    def test_each_scope_entry_is_a_fresh_token(self):
        router, _ = _router()

        def _body() -> None:
            with http.context_scope(_ctx("aut-a")):
                for _ in range(3):
                    with call_identity.role_scope(CallRole.AUT):
                        router.generate("u", max_tokens=8)

        _in_fresh_thread(_body)
        assert _started(router) == {("aut", "aut-a"): 3}


# ─────────────────── (b) deletion controls for the token ───────────────────


def _claim_never_spends() -> CallRole:
    """The guard deleted: the bound scope's role every time."""
    entry = call_identity._current_role_token.get()
    return CallRole.UNATTRIBUTED if entry is None else entry.role


_FLAG: ContextVar[Any] = ContextVar("test_1227_claimed_flag", default=None)


def _claim_contextvar_flag() -> CallRole:
    """A "claimed" flag in a contextvar in place of the shared entry's test-and-set (the shape pass 5 refused)."""
    entry = call_identity._current_role_token.get()
    if entry is None or _FLAG.get() is entry:
        return CallRole.UNATTRIBUTED
    _FLAG.set(entry)
    return entry.role


class TestRoleTokenDeletionControls:
    """Each broken claim makes the red tests' predicate false, so the red tests can fail (see the module
    docstring for which scenario each broken claim reaches)."""

    @pytest.mark.parametrize("scenario", [_scenario_unmarked_thread, _scenario_inline, _scenario_per_call_copy])
    def test_a_claim_that_never_spends_goes_red(self, monkeypatch, scenario):
        monkeypatch.setattr(call_identity, "claim_call_role", _claim_never_spends)
        assert scenario() == {("aut", "aut-a"): 2} != _EXPECTED_ONE_CLAIM

    def test_a_contextvar_flag_goes_red_when_the_scope_is_copied_per_call(self, monkeypatch):
        monkeypatch.setattr(call_identity, "claim_call_role", _claim_contextvar_flag)
        assert _scenario_per_call_copy() == {("aut", "aut-a"): 2} != _EXPECTED_ONE_CLAIM

    def test_a_contextvar_flag_still_spends_when_the_router_is_called_from_one_context(self, monkeypatch):
        """Pins WHY (i) and (ii) alone do not discriminate a token from a flag: the claim runs in the caller's
        context, before the router's own copy. If the claim ever moves inside a copy, this test changes."""
        monkeypatch.setattr(call_identity, "claim_call_role", _claim_contextvar_flag)
        assert _scenario_unmarked_thread() == _EXPECTED_ONE_CLAIM
        assert _scenario_inline() == _EXPECTED_ONE_CLAIM


# ────────────────────── (c) _normalize_request_context ──────────────────────

_KEYS = (
    "agent",
    "agent_id",
    "role",
    "component",
    "request_id",
    "session_id",
    "lane",
    "parent_request_id",
    "provider_hint",
    "allowed_s",
    "AGENT_ID",
    "x-maxim-agent-id",
    "identity",
    "",
)
_VALUES: tuple[Any, ...] = (None, "evil", "aut", "narrator", "unattributed", "sim_orchestrator", 7, ["l"])
_LAYERED = ("request_id", "session_id", "lane")


def _bound() -> http.RequestContext:
    return http.RequestContext(
        request_id="bound-req",
        agent_id="bound-agent",
        session_id="bound-sess",
        lane="bound-lane",
        parent_request_id="bound-parent",
        role="narrator",
        component="bound-comp",
    )


class TestNormalizeRequestContext:
    """No request-dict key changes the bound ``agent_id`` or ``role`` (note §3.1, §3.9)."""

    def _normalize(self, d: dict[str, Any] | None) -> Any:
        from maxim.agents.llm_worker import _normalize_request_context

        return _normalize_request_context(d)

    def _dicts(self):
        for key, value in itertools.product(_KEYS, _VALUES):
            yield {key: value}
        for (k1, v1), (k2, v2) in itertools.combinations(itertools.product(_KEYS[:8], _VALUES[:4]), 2):
            if k1 != k2:
                yield {k1: v1, k2: v2}
        yield {k: "evil" for k in _KEYS}
        yield {}

    def test_no_dict_value_changes_the_bound_agent_id_or_role(self):
        with http.context_scope(_bound()):
            reset = call_identity.set_dispatch_role(CallRole.AUT)
            try:
                n = 0
                for d in self._dicts():
                    out = self._normalize(d)
                    assert (out.agent_id, out.role) == ("bound-agent", "aut"), d
                    assert out.parent_request_id == "bound-parent", d
                    n += 1
            finally:
                call_identity.reset_dispatch_role(reset)
        assert n > 300

    def test_unbound_is_named_never_blank(self):
        for d in itertools.chain([None], self._dicts()):
            out = self._normalize(d)
            assert out.agent_id == call_identity.UNATTRIBUTED_AGENT_ID, d
            assert out.role == CallRole.UNATTRIBUTED.value, d
            assert out.parent_request_id is None, d

    def test_a_bound_context_without_an_agent_id_is_unattributed(self):
        with http.context_scope(http.RequestContext(request_id="r", agent_id=None)):
            assert self._normalize({"agent_id": "evil"}).agent_id == call_identity.UNATTRIBUTED_AGENT_ID

    def test_only_non_none_dict_values_layer(self):
        with http.context_scope(_bound()):
            for key in _LAYERED:
                assert getattr(self._normalize({key: None}), key) == getattr(_bound(), key)
                assert getattr(self._normalize({key: "dict-v"}), key) == "dict-v"
            # component: the legacy agent keys feed it, in precedence component > agent > agent_id
            assert self._normalize({}).component == "bound-comp"
            assert self._normalize({"component": None, "agent": None}).component == "bound-comp"
            assert self._normalize({"agent_id": "llm_worker"}).component == "llm_worker"
            assert self._normalize({"agent": "a", "agent_id": "b"}).component == "a"
            assert self._normalize({"component": "c", "agent": "a"}).component == "c"
            # a dict's parent_request_id never replaces the bound one
            assert self._normalize({"parent_request_id": "evil"}).parent_request_id == "bound-parent"

    def test_the_bound_role_field_is_not_the_role(self):
        """The role comes from the router's per-dispatch claim, never from a bound context's ``role`` field."""
        with http.context_scope(_bound()):  # role="narrator" bound, no dispatch in progress
            assert self._normalize({"role": "aut"}).role == "unattributed"


# ───────────────────────────── (d) warmup ─────────────────────────────


def test_warmup_is_not_counted():
    router, backend = _router()
    before = call_accounting.snapshot()[router.call_serial]
    assert router.warmup() is True
    assert router.wait_ready(timeout=10)
    assert backend.warm_calls == 1  # the warmup did reach the backend
    assert call_accounting.snapshot()[router.call_serial] == before


# ──────────────────────── (e) unbound and bound keys ────────────────────────


def test_an_unbound_dispatch_counts_unattributed():
    router, _ = _router()
    _in_fresh_thread(lambda: router.generate("u", max_tokens=8))
    assert _started(router) == {UNATTR: 1}
    ids = _identities(router)
    assert ids[UNATTR]["success"] == 1


def test_a_bound_dispatch_counts_role_and_agent_id():
    router, _ = _router()

    def _body() -> None:
        with http.context_scope(_ctx("x")):
            with call_identity.role_scope(CallRole.AUT):
                router.generate("u", max_tokens=8)

    _in_fresh_thread(_body)
    assert _started(router) == {("aut", "x"): 1}
    assert _identities(router)[("aut", "x")]["success"] == 1


# ─────────────────────── (f) (g) (j) the LLMWorker ───────────────────────


class _StubPool:
    """Stores each submitted job; the test runs it on a thread of its choosing (the real pool's executor and
    dispatcher threads copy no context)."""

    def __init__(self) -> None:
        self.jobs: list[tuple[str, Any]] = []

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def submit(self, *, lane: str, job_id: str, fn: Any, priority: int) -> None:
        self.jobs.append((job_id, fn))


def _worker(role: CallRole) -> tuple[Any, Any, _StubPool]:
    from maxim.agents.llm_worker import LLMWorker

    router, _ = _router()
    pool = _StubPool()
    worker = LLMWorker(llm=router, pool=pool, stale_threshold_s=600.0, llm_timeout_s=30.0, role=role)
    worker.start()
    return worker, router, pool


def _submit(worker: Any) -> bool:
    from maxim.agents.autonomy import AutonomyLevel
    from maxim.agents.bus import StructuredContext
    from maxim.agents.llm_worker import ModeInfo

    return worker.submit_context(
        context=StructuredContext(timestamp=time.time(), cli_inputs=["maxim hello"]),
        mode=ModeInfo(
            name="active",
            goal="assist the user",
            context_prompt="You are a helpful assistant.",
            max_response_tokens=64,
            context_window_tokens=2048,
        ),
        autonomy_level=AutonomyLevel.SUPERVISED,
        internet_access=False,
        internet_policy_summary="",
        triggering_input="maxim hello",
        use_tool_prompting=True,
        available_tools={"respond"},
        tool_descriptions={"respond": "Send a message"},
        deliberation_available=True,
        deferred_inputs=[],
    )


def _submit_on_thread(worker: Any, agent_id: str) -> None:
    def _body() -> None:
        with http.context_scope(_ctx(agent_id)):
            assert _submit(worker) is True

    _in_fresh_thread(_body)


class TestLLMWorkerIdentity:
    def test_the_pool_job_re_enters_the_submitters_capture(self):
        worker, router, pool = _worker(CallRole.AUT)
        try:
            _submit_on_thread(worker, "aut-1")
            assert len(pool.jobs) == 1
            assert http.current_context() is None  # the job's thread binds nothing of its own
            proposal = _in_fresh_thread(pool.jobs[0][1])
            assert proposal is not None
            assert _started(router) == {("aut", "aut-1"): 1}
        finally:
            worker.stop()

    def test_the_capture_is_a_value_never_a_context(self):
        worker, _router_, pool = _worker(CallRole.AUT)
        try:
            _submit_on_thread(worker, "aut-1")
            request = worker._last_request
            assert isinstance(request.identity, http.RequestContext)
            assert request.identity.agent_id == "aut-1"
            for f in dataclasses.fields(request):
                assert not isinstance(getattr(request, f.name), contextvars.Context), f.name
        finally:
            worker.stop()

    def test_an_unbound_submit_is_unattributed_agent_with_the_workers_role(self):
        worker, router, pool = _worker(CallRole.AUT)
        try:
            _in_fresh_thread(lambda: _submit(worker))
            assert worker._last_request.identity is None
            _in_fresh_thread(pool.jobs[0][1])
            assert _started(router) == {("aut", "unattributed"): 1}
        finally:
            worker.stop()

    def test_a_requeue_reuses_the_capture_through_run_request(self, monkeypatch):
        """(g) ``_resubmit`` goes through ``_run_request`` → ``_call_llm_with_timeout`` and re-enters the
        submit-time capture, never a stored ``contextvars.Context`` and never the requeuing thread's binding."""
        from maxim.agents.llm_worker import LLMWorker

        worker, router, pool = _worker(CallRole.AUT)
        seen: list[str] = []
        orig_process = LLMWorker._run_request
        orig_call = LLMWorker._call_llm_with_timeout

        def _spy_process(self: Any, request: Any) -> Any:
            seen.append("process")
            return orig_process(self, request)

        def _spy_call(self: Any, *a: Any, **k: Any) -> Any:
            seen.append("call")
            return orig_call(self, *a, **k)

        monkeypatch.setattr(LLMWorker, "_run_request", _spy_process)
        monkeypatch.setattr(LLMWorker, "_call_llm_with_timeout", _spy_call)
        try:
            _submit_on_thread(worker, "aut-1")
            _in_fresh_thread(pool.jobs[0][1])
            request = worker._last_request
            captured = request.identity

            def _requeue() -> None:
                with http.context_scope(_ctx("someone-else")):
                    assert worker.requeue_request(request) is True

            _in_fresh_thread(_requeue)
            assert request.identity is captured  # never re-captured
            assert len(pool.jobs) == 2
            _in_fresh_thread(pool.jobs[1][1])
            assert seen == ["process", "call", "process", "call"]
            assert _started(router) == {("aut", "aut-1"): 2}
        finally:
            worker.stop()

    def test_a_swapped_worker_records_the_key_b0b_refuses(self):
        """(j) The narrator's worker handed the AUT's loop (note §3.7, pass 3 F1): the role and the serial flip
        together, so the AUT's ``agent_id`` with a non-``aut`` role is what B0b keys its refusal on."""
        worker, router, pool = _worker(CallRole.NARRATOR)
        try:
            _submit_on_thread(worker, "aut-7")
            _in_fresh_thread(pool.jobs[0][1])
            assert _started(router) == {("narrator", "aut-7"): 1}
        finally:
            worker.stop()

    def test_the_worker_requires_a_callrole(self):
        from maxim.agents.llm_worker import LLMWorker

        router, _ = _router()
        with pytest.raises(TypeError):
            LLMWorker(llm=router)  # type: ignore[call-arg]
        with pytest.raises(TypeError):
            LLMWorker(llm=router, role="aut")  # type: ignore[arg-type]


# ──────────────────────────── (h) the cap ────────────────────────────


def test_the_per_identity_cap_buckets_new_ids_and_keeps_reserved_ones(monkeypatch):
    monkeypatch.setattr(call_accounting, "_RESERVED_AGENT_IDS", set(call_accounting._RESERVED_AGENT_IDS))
    call_accounting.reserve_agent_id("the-aut")
    cap = call_accounting.MAX_AGENT_IDS_PER_SERIAL
    serial = call_accounting.register_router()
    for i in range(cap):
        call_accounting.record_start(serial, ("npc", f"npc-{i}"))
    ids = call_accounting.snapshot()[serial]["identities"]
    assert len(ids) == cap and ("npc", call_accounting.OTHER_AGENT_ID) not in ids

    call_accounting.record_start(serial, ("npc", "npc-over-1"))
    call_accounting.record_start(serial, ("npc", "npc-over-2"))
    call_accounting.record_start(serial, ("npc", "npc-0"))  # an id already keyed keeps its key past the cap
    call_accounting.record_start(serial, ("aut", "npc-0"))  # ... under another role too
    for reserved in ("the-aut", "sim_orchestrator", "unattributed"):
        call_accounting.record_start(serial, ("aut", reserved))
    ids = call_accounting.snapshot()[serial]["identities"]
    assert ids[("npc", call_accounting.OTHER_AGENT_ID)]["started"] == 2
    assert ("npc", "npc-over-1") not in ids and ("npc", "npc-over-2") not in ids
    assert ids[("npc", "npc-0")]["started"] == 2
    assert ids[("aut", "npc-0")]["started"] == 1
    for reserved in ("the-aut", "sim_orchestrator", "unattributed"):
        assert ids[("aut", reserved)]["started"] == 1


# ─────────────────────────── (i) validation ───────────────────────────


def test_request_context_rejects_an_unknown_role():
    with pytest.raises(ValueError):
        http.RequestContext(request_id="r", role="bogus")
    for role in CallRole:
        assert http.RequestContext(request_id="r", role=role.value).role == role.value


def test_role_scope_rejects_a_string():
    with pytest.raises(TypeError):
        with call_identity.role_scope("aut"):  # type: ignore[arg-type]
            pass
    assert call_identity._current_role_token.get() is None


def test_the_delta_refuses_a_vanished_or_falling_identity():
    """B0b reads per-identity counts from ``call_accounting.delta``: an identity that disappears or whose count falls
    between the two snapshots makes the window untrustworthy, reported as a problem, never silently dropped."""
    key = ("aut", "sim_aut")
    base = {"entries": {}, "counts": {"started": 2}}
    start = {1: {**base, "identities": {key: {"started": 2, "success": 2}}}}

    window, problems = call_accounting.delta(start, {1: {**base, "identities": {}}})
    assert any("vanished" in p and "sim_aut" in p for p in problems), problems

    window, problems = call_accounting.delta(start, {1: {**base, "identities": {key: {"started": 2, "success": 1}}}})
    assert any("fell" in p and "sim_aut" in p for p in problems), problems
    assert key not in window[1]["identities"]

    window, problems = call_accounting.delta(start, {1: {**base, "identities": {key: {"started": 3, "success": 2}}}})
    assert not problems and window[1]["identities"] == {key: {"started": 1, "success": 0}}
