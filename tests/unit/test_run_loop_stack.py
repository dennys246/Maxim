"""``bootstrap.run_loop_stack``: the one sanctioned ``run_agentic_loop`` caller (docs/plans/loop_stack_builder.md).

Pins the classification of every loop parameter, the required-keyword TypeError for each STACK keyword, the three
checks (the hub both ways, the coach, embodiment, and the ``llm_worker=None`` rule), that nothing is mutated, and that
every argument reaches the loop unchanged.
"""

from __future__ import annotations

import inspect
from types import SimpleNamespace
from typing import Any

import pytest

from maxim.runtime import agent_loop, bootstrap
from maxim.runtime.bootstrap import LOOP_PARAMETERS, run_loop_stack

# the two worker statements, the run's agent_id (#1227) and the world-integration gate's three statements (#1858):
# run_loop_stack keywords, not loop parameters
_EXTRA = ("acting_coach", "is_embodied", "identity", "bio", "omitted", "optional")


def _bio(hub: Any = None) -> Any:
    """A stack whose five sourced components are distinct objects (``hub`` its hub, when given), and no DN."""
    return SimpleNamespace(
        hippocampus=hub.hippocampus if hub is not None else object(),
        memory_hub=hub,
        pain_bus=object(),
        bio_enrichment_pipeline=object(),
        thought_gate=object(),
        default_network=None,
    )


def _stack_kwargs(**over: Any) -> dict[str, Any]:
    """A call every check passes: each world component is the stack's own (a DN on the stack's bus and a trigger on
    that DN), and the hub, when ``_hub`` gives none, is stated ``optional``."""
    hub = over.pop("_hub", None)
    bio = _bio(hub)
    worker = SimpleNamespace(acting_coach=None, is_embodied=False)
    kw: dict[str, Any] = {name: object() for name, kind in LOOP_PARAMETERS.items() if kind == "stack"}
    dn = SimpleNamespace(pain_bus=bio.pain_bus)
    kw.update(
        agent=SimpleNamespace(memory_hub=hub),
        state=SimpleNamespace(data={}),
        memory_hub=hub,
        hippocampus=bio.hippocampus,
        pain_bus=bio.pain_bus,
        bio_enrichment_pipeline=bio.bio_enrichment_pipeline,
        thought_gate=bio.thought_gate,
        default_network=dn,
        imagination_trigger=SimpleNamespace(default_network=dn),
        llm_worker=worker,
        aut_mode="llm-primary",
        consolidation="full",
        acting_coach=None,
        is_embodied=False,
        identity="test_agent",
        bio=bio,
        omitted={},
        optional={} if hub is not None else {"memory_hub": "a test with no hub (#1858)"},
    )
    kw.update(over)
    return kw


class _Hub:
    """A hub with a hippocampus (``hippocampus is memory_hub.hippocampus``, R1)."""

    def __init__(self) -> None:
        self.hippocampus = object()


@pytest.fixture
def recorded(monkeypatch: pytest.MonkeyPatch) -> list[tuple[tuple[Any, ...], dict[str, Any]]]:
    calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    monkeypatch.setattr(agent_loop, "run_agentic_loop", lambda *a, **k: calls.append((a, k)))
    return calls


def test_the_classification_covers_the_loops_signature_exactly() -> None:
    params = inspect.signature(agent_loop.run_agentic_loop).parameters
    assert set(LOOP_PARAMETERS) == set(params), (
        f"unclassified: {sorted(set(params) - set(LOOP_PARAMETERS))}; "
        f"stale: {sorted(set(LOOP_PARAMETERS) - set(params))}"
    )
    assert set(LOOP_PARAMETERS.values()) == {"stack", "run"}
    assert sum(v == "stack" for v in LOOP_PARAMETERS.values()) == 27
    assert sum(v == "run" for v in LOOP_PARAMETERS.values()) == 12


def test_the_signature_is_keyword_only_with_stack_required_and_run_defaulted_as_the_loop_defaults() -> None:
    mine = inspect.signature(run_loop_stack).parameters
    loop = inspect.signature(agent_loop.run_agentic_loop).parameters
    assert set(mine) == set(LOOP_PARAMETERS) | set(_EXTRA)
    for name, p in mine.items():
        assert p.kind is inspect.Parameter.KEYWORD_ONLY, f"{name} is not keyword-only"
        if name in _EXTRA or LOOP_PARAMETERS[name] == "stack":
            assert p.default is inspect.Parameter.empty, f"STACK keyword {name} has a default"
        else:
            assert p.default == loop[name].default, f"RUN keyword {name}'s default differs from the loop's"
    assert not any(p.kind is inspect.Parameter.VAR_KEYWORD for p in mine.values()), "a ** catch-all reopens the hole"


@pytest.mark.parametrize("name", sorted([n for n, k in LOOP_PARAMETERS.items() if k == "stack"] + list(_EXTRA)))
def test_omitting_any_stack_keyword_is_a_type_error(name: str, recorded: list[Any]) -> None:
    kw = _stack_kwargs()
    kw.pop(name)
    with pytest.raises(TypeError, match=name):
        run_loop_stack(**kw)
    assert recorded == []


def test_every_argument_reaches_the_loop_unchanged(recorded: list[Any]) -> None:
    kw = _stack_kwargs(max_steps=7, run_id="r", target_hz=2.0, end_bound=object(), planning_liveness=True)
    run_loop_stack(**kw)
    [(args, got)] = recorded
    assert args == ()  # every argument by keyword, the six positionals too (review round, wire SF)
    for name in LOOP_PARAMETERS:
        expected = kw.get(name, inspect.signature(run_loop_stack).parameters[name].default)
        assert got[name] is expected or got[name] == expected, name
    assert set(got) == set(LOOP_PARAMETERS)  # the worker and world statements are not forwarded


def test_a_keyword_only_loop_stub_still_works(monkeypatch: pytest.MonkeyPatch) -> None:
    """``test_api_core``'s ``def run_agentic_loop(**kwargs)`` and the atonia lambda take keywords only: a migrated site
    must still reach them."""
    seen: list[dict[str, Any]] = []

    def run_agentic_loop(**kwargs: Any) -> None:
        seen.append(kwargs)

    monkeypatch.setattr(agent_loop, "run_agentic_loop", run_agentic_loop)
    kw = _stack_kwargs()
    run_loop_stack(**kw)
    [got] = seen
    assert got["agent"] is kw["agent"] and got["executor"] is kw["executor"]
    assert set(got) == set(LOOP_PARAMETERS)


def test_loop_parameters_is_typed_with_the_two_literals() -> None:
    # the stored annotation string is unparsed, so Python normalizes its quotes
    assert bootstrap.__annotations__["LOOP_PARAMETERS"].replace("'", '"') == 'dict[str, Literal["stack", "run"]]'


def test_a_hub_handed_to_the_loop_but_not_wired_raises(recorded: list[Any]) -> None:
    kw = _stack_kwargs()
    kw["memory_hub"] = object()  # the agent holds None
    with pytest.raises(ValueError, match="memory hub"):
        run_loop_stack(**kw)
    assert recorded == []


def test_a_wired_agent_handed_no_hub_raises(recorded: list[Any]) -> None:
    hub = _Hub()
    kw = _stack_kwargs(_hub=hub)
    kw["memory_hub"] = None
    with pytest.raises(ValueError, match="memory hub"):
        run_loop_stack(**kw)
    assert recorded == []


def test_a_different_hub_raises_and_the_same_hub_passes(recorded: list[Any]) -> None:
    hub = _Hub()
    kw = _stack_kwargs(_hub=hub)
    kw["memory_hub"] = object()
    with pytest.raises(ValueError, match="memory hub"):
        run_loop_stack(**kw)
    run_loop_stack(**_stack_kwargs(_hub=hub))
    assert len(recorded) == 1


def test_a_coach_the_worker_does_not_hold_raises(recorded: list[Any]) -> None:
    coach = object()
    kw = _stack_kwargs(acting_coach=coach)  # the worker's coach is None
    with pytest.raises(ValueError, match="acting_coach"):
        run_loop_stack(**kw)
    kw = _stack_kwargs()
    kw["llm_worker"] = SimpleNamespace(acting_coach=coach, is_embodied=False)
    with pytest.raises(ValueError, match="acting_coach"):
        run_loop_stack(**kw)  # stated None, the worker holds one
    kw["acting_coach"] = coach
    run_loop_stack(**kw)
    assert len(recorded) == 1


def test_the_coach_is_compared_by_identity_not_equality(recorded: list[Any]) -> None:
    class _Eq:
        def __eq__(self, other: object) -> bool:
            return True

        __hash__ = object.__hash__

    kw = _stack_kwargs(acting_coach=_Eq())
    kw["llm_worker"] = SimpleNamespace(acting_coach=_Eq(), is_embodied=False)
    with pytest.raises(ValueError, match="acting_coach"):
        run_loop_stack(**kw)


def test_an_embodiment_the_worker_does_not_say_raises(recorded: list[Any]) -> None:
    with pytest.raises(ValueError, match="is_embodied"):
        run_loop_stack(**_stack_kwargs(is_embodied=True))
    kw = _stack_kwargs(is_embodied=True)
    kw["llm_worker"] = SimpleNamespace(acting_coach=None, is_embodied=True)
    run_loop_stack(**kw)
    assert len(recorded) == 1


def test_without_a_worker_the_call_must_say_no_coach_and_not_embodied(recorded: list[Any]) -> None:
    for over in ({"acting_coach": object()}, {"is_embodied": True}):
        kw = _stack_kwargs(**over)
        kw["llm_worker"] = None
        with pytest.raises(ValueError, match="llm_worker=None"):
            run_loop_stack(**kw)
    kw = _stack_kwargs()
    kw["llm_worker"] = None
    run_loop_stack(**kw)
    assert len(recorded) == 1


def test_a_bare_mock_worker_fails_loudly(recorded: list[Any]) -> None:
    from unittest.mock import MagicMock

    kw = _stack_kwargs()
    kw["llm_worker"] = MagicMock()
    with pytest.raises(ValueError):
        run_loop_stack(**kw)
    kw["llm_worker"] = SimpleNamespace()
    with pytest.raises(AttributeError):
        run_loop_stack(**kw)
    assert recorded == []


def test_nothing_is_mutated(recorded: list[Any]) -> None:
    hub = _Hub()
    kw = _stack_kwargs(_hub=hub)
    worker, agent = kw["llm_worker"], kw["agent"]
    before = (dict(vars(worker)), dict(vars(agent)))
    run_loop_stack(**kw)
    assert (dict(vars(worker)), dict(vars(agent))) == before


def test_the_loop_is_looked_up_when_called_not_bound_at_import() -> None:
    assert "run_agentic_loop" not in vars(bootstrap), "bootstrap binds the loop at import: a patch would miss it"


def test_the_agents_memory_hub_property_reads_the_wired_hub_and_is_read_only() -> None:
    from maxim.agents.maxim_agent import MaximAgent

    prop = inspect.getattr_static(MaximAgent, "memory_hub")
    assert isinstance(prop, property) and prop.fset is None
    fake = SimpleNamespace(memory=SimpleNamespace(_memory_hub=None))
    assert prop.fget(fake) is None
    hub = object()
    fake.memory._memory_hub = hub
    assert prop.fget(fake) is hub


# ── #1227: the loop seam binds the run's agent_id (owner decision I9) ────────────────────────────────────────────────


def test_the_loop_runs_inside_a_scope_bound_to_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    from maxim.utils import http

    seen: list[Any] = []
    monkeypatch.setattr(agent_loop, "run_agentic_loop", lambda **k: seen.append(http.current_context()))
    run_loop_stack(**_stack_kwargs(identity="console_agent"))
    [ctx] = seen
    assert ctx is not None and ctx.agent_id == "console_agent"
    assert ctx.role is None  # identity is an agent_id, never a role (pass 2 DNB-A)
    assert http.current_context() is None  # the scope is restored when the loop returns


def test_the_scope_keeps_an_outer_session_id_and_replaces_its_agent_id(monkeypatch: pytest.MonkeyPatch) -> None:
    from maxim.utils import http

    seen: list[Any] = []
    monkeypatch.setattr(agent_loop, "run_agentic_loop", lambda **k: seen.append(http.current_context()))
    with http.context_scope(http.new_request_context(agent_id="sim_orchestrator", session_id="sess-1")):
        run_loop_stack(**_stack_kwargs(identity="sim_aut"))
        assert http.current_context().agent_id == "sim_orchestrator"
    [ctx] = seen
    assert (ctx.agent_id, ctx.session_id) == ("sim_aut", "sess-1")


@pytest.mark.parametrize("bad", ["", "   ", None, 7])
def test_a_blank_or_non_string_identity_raises_before_the_loop(bad: Any, recorded: list[Any]) -> None:
    with pytest.raises(ValueError, match="identity"):
        run_loop_stack(**_stack_kwargs(identity=bad))
    assert recorded == []


# ── #1858: the world-integration gate, runtime half (docs/plans/world_integration_gate_approach.md, R1-R6) ───────────


def test_world_components_are_stack_keywords_and_the_exclusions_are_deliberate() -> None:
    stack = {n for n, k in LOOP_PARAMETERS.items() if k == "stack"}
    assert bootstrap.WORLD_COMPONENTS == (
        "hippocampus",
        "memory_hub",
        "pain_bus",
        "bio_enrichment_pipeline",
        "thought_gate",
        "default_network",
        "imagination_trigger",
    )
    assert set(bootstrap.WORLD_COMPONENTS) <= stack
    assert not _NOT_WORLD & set(bootstrap.WORLD_COMPONENTS)
    assert bootstrap.STACK_SOURCED == bootstrap.WORLD_COMPONENTS[:5]
    assert set(bootstrap.WORLD_COMPONENTS) - set(bootstrap.STACK_SOURCED) == {"default_network", "imagination_trigger"}


# Every STACK keyword that is deliberately NOT a world component, each named: the loop's identity and its per-run
# objects (built by every site, never sourced from a bio stack), the per-world instruments with no stack to source
# them, and consolidation (None: the loop's default session end). A new stack keyword fails the partition below until
# it is classified as a world component or added here with its reason (#1858 review NIT).
_NOT_WORLD = {
    "agent", "environment", "state", "memory", "decision_engine", "executor", "autonomy_controller", "llm_worker",
    "aut_mode", "state_home", "percept_source", "response_policy", "action_sink",  # the site's own per-run objects
    "evaluators", "protocol_registry", "sim_adapter",  # per-world instruments
    "substrate_telemetry", "substrate_policy", "substrate_action_gate",  # per-world substrate hooks
    "consolidation",  # None is the loop's default session end
}  # fmt: skip


def test_the_stack_keywords_partition_into_world_components_and_named_exclusions() -> None:
    stack = {n for n, k in LOOP_PARAMETERS.items() if k == "stack"}
    world = set(bootstrap.WORLD_COMPONENTS)
    assert not world & _NOT_WORLD
    assert world | _NOT_WORLD == stack, (
        f"unclassified stack keywords: {sorted(stack - world - _NOT_WORLD)}; stale: {sorted((world | _NOT_WORLD) - stack)}"
    )


def test_the_stacks_component_fields_exist_on_the_real_bio_stack() -> None:
    from dataclasses import fields

    from maxim.runtime.bio_stack import BioStack

    names = {f.name for f in fields(BioStack)}
    assert set(bootstrap.STACK_SOURCED) | {"default_network"} <= names


def test_the_absent_list_is_written_to_the_run_state_keeping_its_other_runtime_keys(recorded: list[Any]) -> None:
    kw = _stack_kwargs()  # no hub: memory_hub is optional and arrives None
    kw["state"].data["maxim_runtime"] = {"mode": "active", "interests": ["x"]}
    run_loop_stack(**kw)
    assert kw["state"].data["maxim_runtime"] == {
        "mode": "active",
        "interests": ["x"],
        "loop_components_absent": ["memory_hub"],
        "loop_components_omitted": [],
    }
    assert bootstrap.loop_components_absent(kw["state"]) == ["memory_hub"]
    assert bootstrap.loop_components_omitted(kw["state"]) == []


def test_a_fully_wired_call_records_an_empty_list_not_a_missing_key(recorded: list[Any]) -> None:
    kw = _stack_kwargs(_hub=_Hub())
    run_loop_stack(**kw)
    assert kw["state"].data["maxim_runtime"]["loop_components_absent"] == []
    assert bootstrap.loop_components_absent(SimpleNamespace(data={})) is None  # missing key: unknown, never []
    assert bootstrap.loop_components_omitted(SimpleNamespace(data={})) is None


def test_an_omitted_component_is_not_recorded_absent(recorded: list[Any]) -> None:
    kw = _stack_kwargs(_hub=_Hub(), imagination_trigger=None, omitted={"imagination_trigger": "never wired (#1)"})
    run_loop_stack(**kw)
    assert kw["state"].data["maxim_runtime"]["loop_components_absent"] == []
    # owner decision 2026-12-05: the call's stated omissions are recorded beside it, sorted
    assert kw["state"].data["maxim_runtime"]["loop_components_omitted"] == ["imagination_trigger"]


def test_the_omitted_record_is_the_calls_keys_sorted(recorded: list[Any]) -> None:
    kw = _stack_kwargs(
        _hub=_Hub(),
        imagination_trigger=None,
        default_network=None,
        omitted={"imagination_trigger": "never wired (#1)", "default_network": "never wired (#1)"},
    )
    run_loop_stack(**kw)
    assert bootstrap.loop_components_omitted(kw["state"]) == ["default_network", "imagination_trigger"]


def test_the_record_is_one_info_structured_event(recorded: list[Any], monkeypatch: pytest.MonkeyPatch) -> None:
    import logging

    from maxim.utils import structured_logging

    events: list[tuple[Any, ...]] = []
    monkeypatch.setattr(
        structured_logging, "log_structured", lambda lg, lvl, ev, data=None, msg="": events.append((lvl, ev, data))
    )
    run_loop_stack(**_stack_kwargs())
    assert events == [
        (logging.INFO, "loop_components_absent", {"identity": "test_agent", "absent": ["memory_hub"], "omitted": []})
    ]


def test_a_breach_raises_before_the_state_is_written(recorded: list[Any]) -> None:
    kw = _stack_kwargs(pain_bus=object())
    with pytest.raises(ValueError, match="pain_bus"):
        run_loop_stack(**kw)
    assert kw["state"].data == {} and recorded == []


@pytest.mark.parametrize("name", ["pain_bus", "thought_gate", "bio_enrichment_pipeline"])
def test_r1_a_look_alike_component_raises_and_the_stacks_own_passes(name: str, recorded: list[Any]) -> None:
    with pytest.raises(ValueError, match=f"{name}= is not the bio stack's own"):
        run_loop_stack(**_stack_kwargs(**{name: object()}))
    run_loop_stack(**_stack_kwargs())
    assert len(recorded) == 1


def test_r1_a_hub_not_the_stacks_raises(recorded: list[Any]) -> None:
    hub = _Hub()
    kw = _stack_kwargs(_hub=hub)
    kw["bio"].memory_hub = _Hub()  # the agent and the loop agree on a hub the stack does not hold
    with pytest.raises(ValueError, match="memory_hub= is not the bio stack's own"):
        run_loop_stack(**kw)


def test_r1_the_hippocampus_must_be_the_stacks(recorded: list[Any]) -> None:
    """#1858 review: with no hub to compare against, the hippocampus is still checked against the stack's own."""
    kw = _stack_kwargs(hippocampus=object())  # no hub (stated optional): only bio.hippocampus can catch it
    with pytest.raises(ValueError, match="hippocampus= is not the bio stack's own"):
        run_loop_stack(**kw)
    run_loop_stack(**_stack_kwargs())
    assert len(recorded) == 1


def test_r1_the_hippocampus_must_be_the_hubs(recorded: list[Any]) -> None:
    hub = _Hub()
    stray = object()
    kw = _stack_kwargs(_hub=hub, hippocampus=stray)
    kw["bio"].hippocampus = stray  # the stack agrees, the hub does not: only the hub check can catch it
    with pytest.raises(ValueError, match="hippocampus= is not the memory hub's"):
        run_loop_stack(**kw)
    run_loop_stack(**_stack_kwargs(_hub=hub))
    assert len(recorded) == 1


def test_r1_a_dn_must_be_the_stacks_when_the_stack_built_one(recorded: list[Any]) -> None:
    kw = _stack_kwargs()
    kw["bio"].default_network = SimpleNamespace(pain_bus=kw["bio"].pain_bus)
    with pytest.raises(ValueError, match="default_network= is not the one the bio stack built"):
        run_loop_stack(**kw)
    kw["default_network"] = kw["bio"].default_network
    kw["imagination_trigger"] = SimpleNamespace(default_network=kw["default_network"])
    run_loop_stack(**kw)
    assert len(recorded) == 1


def test_r1_a_dn_on_a_learner_less_bus_raises_and_one_with_no_bus_passes(recorded: list[Any]) -> None:
    dn = SimpleNamespace(pain_bus=object())  # a DefaultNetwork given no bus builds its own
    with pytest.raises(ValueError, match="pain bus is not the bio stack's"):
        run_loop_stack(**_stack_kwargs(default_network=dn, imagination_trigger=SimpleNamespace(default_network=dn)))
    dn = SimpleNamespace(pain_bus=None)  # pain detection off: no bus at all
    run_loop_stack(**_stack_kwargs(default_network=dn, imagination_trigger=SimpleNamespace(default_network=dn)))
    assert len(recorded) == 1


def test_r1_a_closed_dn_raises(recorded: list[Any]) -> None:
    """#1858 PR B: ``close()`` is terminal, so a closed DN would only log a refused start while the run records it
    present (the Minecraft harness's per-run session end closed its stack DN after run 1). Fail closed."""
    kw = _stack_kwargs()
    kw["default_network"].is_closed = True
    with pytest.raises(ValueError, match="default_network= is closed"):
        run_loop_stack(**kw)
    kw["default_network"].is_closed = False
    run_loop_stack(**kw)
    assert len(recorded) == 1


def test_r1_a_trigger_on_another_dn_raises(recorded: list[Any]) -> None:
    other = SimpleNamespace(pain_bus=None)
    with pytest.raises(ValueError, match="imagination trigger gates on another default network"):
        run_loop_stack(**_stack_kwargs(imagination_trigger=SimpleNamespace(default_network=other)))


def test_r1_reads_the_triggers_public_property() -> None:
    from maxim.imagination.trigger import ImaginationTrigger

    prop = inspect.getattr_static(ImaginationTrigger, "default_network")
    assert isinstance(prop, property) and prop.fset is None
    dn = object()
    fake = SimpleNamespace(_dn=dn)
    assert prop.fget(fake) is dn


@pytest.mark.parametrize("name", ["pain_bus", "thought_gate", "bio_enrichment_pipeline", "hippocampus"])
def test_r2_dropping_a_component_the_stack_holds_raises_unless_stated(name: str, recorded: list[Any]) -> None:
    with pytest.raises(ValueError, match=f"{name}=None drops the bio stack's own"):
        run_loop_stack(**_stack_kwargs(**{name: None}))
    run_loop_stack(**_stack_kwargs(**{name: None, "omitted": {name: "never wired (#1858)"}}))
    kw = _stack_kwargs(**{name: None})
    kw["optional"] = {**kw["optional"], name: "can be None at run time (#1858)"}
    run_loop_stack(**kw)
    assert len(recorded) == 2
    assert name in kw["state"].data["maxim_runtime"]["loop_components_absent"]


def test_r2_dropping_a_dn_the_stack_built_raises(recorded: list[Any]) -> None:
    kw = _stack_kwargs(default_network=None, imagination_trigger=None, omitted={"imagination_trigger": "x (#1)"})
    kw["bio"].default_network = SimpleNamespace(pain_bus=None)
    with pytest.raises(ValueError, match="default_network=None drops"):
        run_loop_stack(**kw)


@pytest.mark.parametrize("name", ["default_network", "imagination_trigger", "memory_hub"])
def test_r3_an_unstated_none_raises(name: str, recorded: list[Any]) -> None:
    over: dict[str, Any] = {name: None, "optional": {}}
    if name != "memory_hub":
        over["_hub"] = _Hub()
    if name == "default_network":
        over["imagination_trigger"] = None
        over["omitted"] = {"imagination_trigger": "x (#1)"}
    with pytest.raises(ValueError, match=f"{name}=None is not stated"):
        run_loop_stack(**_stack_kwargs(**over))
    assert recorded == []


def _no_stack_kwargs(**over: Any) -> dict[str, Any]:
    kw = _stack_kwargs(
        bio=None,
        **{name: None for name in bootstrap.STACK_SOURCED},
        default_network=None,
        imagination_trigger=None,
        omitted={"default_network": "x (#1)", "imagination_trigger": "x (#1)"},
        optional={},
    )
    kw.update(over)
    return kw


def test_r3_with_no_stack_the_five_need_no_entry_and_r4_records_them(recorded: list[Any]) -> None:
    kw = _no_stack_kwargs()
    run_loop_stack(**kw)
    assert kw["state"].data["maxim_runtime"]["loop_components_absent"] == sorted(bootstrap.STACK_SOURCED)


def test_r3_with_no_stack_the_two_built_beside_it_still_need_an_entry(recorded: list[Any]) -> None:
    with pytest.raises(ValueError, match="default_network=None is not stated"):
        run_loop_stack(**_no_stack_kwargs(omitted={"imagination_trigger": "x (#1)"}))


@pytest.mark.parametrize("name", ["hippocampus", "memory_hub", "pain_bus", "bio_enrichment_pipeline", "thought_gate"])
def test_r6_with_no_stack_a_stack_component_may_not_arrive(name: str, recorded: list[Any]) -> None:
    kw = _no_stack_kwargs(**{name: _Hub() if name == "memory_hub" else object()})
    if name == "memory_hub":
        kw["agent"] = SimpleNamespace(memory_hub=kw["memory_hub"])
    with pytest.raises(ValueError, match="R6"):
        run_loop_stack(**kw)
    assert recorded == []


@pytest.mark.parametrize(
    ("over", "needle"),
    [
        ({"omitted": {"cerebellum": "x (#1)"}}, "not a world component"),
        ({"optional": {"consolidation": "x (#1)"}}, "not a world component"),
        ({"omitted": {"memory_hub": " "}, "optional": {}}, "non-blank reason"),
        ({"optional": {"memory_hub": None}}, "non-blank reason"),
        ({"omitted": {"memory_hub": "a (#1)"}, "optional": {"memory_hub": "b (#1)"}}, "both omitted= and optional="),
        ({"omitted": None}, "must be a mapping"),
        ({"optional": ["memory_hub"]}, "must be a mapping"),
    ],
)
def test_r5_the_tables_are_well_formed(over: dict[str, Any], needle: str, recorded: list[Any]) -> None:
    with pytest.raises(ValueError, match=needle):
        run_loop_stack(**_stack_kwargs(**over))
    assert recorded == []
