"""#1227's COMPOSED gate (review finding DNM-3; design note §3.9, pass 2 SF-B): every LLM call a dual-LLM run makes
is counted under the identity of whoever thought it, judged by an oracle that does not read the role literals.

WHAT IT DRIVES. The real ``start_simulation_mode`` (``tests/unit/_orch_harness.py``), in dual-LLM mode
(``aut_model``), with ``run_arm(..., real_routers=True)``: each ``build_primary_router`` call returns a REAL
``LLMRouter`` (its own ``call_serial``) whose one provider is a scripted backend. So every call goes through the
router's own ``_complete_text`` (where the ``role_scope`` token is claimed) and ``_complete_text_locked`` (where
``call_accounting`` counts it per (role, agent_id)); only the model's answer is scripted. ``FakeRouter`` alone cannot
gate this: it overrides ``generate_json`` and never reaches the counting site (SF-B).

THE ORACLE. ``FakeRouter.classify``: prompt markers (``Mode: ACTIVE`` / ``Mode: SINGULARITY`` plan banners, the
follow-up's tool roster, each component's own prompt opening), read from the prompt AS ITS CALLER WROTE IT (the
harness records it at the router's public entry, because ``_generate_tool_response`` rewrites a ``TOOL_PROMPT`` before
any backend sees it). It never reads a ``CallRole``. ``ORACLE_ROLE`` maps its roles onto whose cognition each is.

ASSERTED, per arm, over the window between a ``call_accounting.snapshot()`` taken just before the run and one taken
after its threads are joined (the whole run, wider than B0b's window, which opens at ``capture_start_provenance``):
  (a) every dispatch counted in the window has the role the oracle gives its prompt, and the window's per-identity
      counts are exactly the dispatches the backend answered (none counted unseen, none seen uncounted);
  (b) no ``unattributed`` role anywhere, no prompt the oracle cannot sort, and every dispatch entered through
      ``generate_json`` (the one entry the oracle reads);
  (c) the run is dual (the provenance's ``aut_router_serial`` and ``language_router_serial`` are two different builds):
      ``aut``-role calls only on the AUT's serial, and only ``aut``-role calls on it;
  (d) the AUT's planning calls carry the stamped AUT id (``provenance.aut_agent_id``), at least one of them a
      success at exactly (AUT serial, ``aut``, that id) (the not-vacuous rule, §3.7), and no call carrying that id
      has any other role;
  (e) every call the run makes is bound to an ``agent_id`` (§3.7: "the composed gate asserts that no main-thread call
      is unbound"). Found by this gate's first run on the branch (2026-11-29): the post-run roundup
      (``report.analyze_simulation`` from ``sim_teardown``) ran on the main thread after every scope had closed and
      was counted at (``narrator``, ``unattributed``); ``sim_teardown`` now binds it to ``sim_orchestrator``.

ARMS (``PROBE_ARMS``; each runs another arm's script under ``aut_model``):
  - ``identity_narrator`` (the narrator script): the AUT's planning worker (``aut_llm_worker``, on the ``sim.aut``
    loop), the narrator's planning worker (``orch_llm_worker``), the roundup;
  - ``identity_imagination`` (an embodied AUT): the scene manifest (``generate_scene_manifest``, main thread), the
    imagination designer's pre-trigger (``aut`` on the main thread, so ``agent_id`` ``sim_orchestrator``, which §3.2
    calls legitimate), the narrator, the AUT, the roundup;
  - ``identity_generative`` (``generative=True``): the generative campaign runner's story narrator (``story_decide``
    / ``story_generate``, ``simulation/narrator.py``), the AUT, the roundup.

NOT COVERED (named, so a reader does not assume them):
  - the AUT's FearAgent LLM review: ``FearGatedExecutor`` sends only code-carrying tools (``bash``, ``write_file``,
    ``write_sandbox_file``, ...) to ``review_code``, and the AUT's ACTIVE-mode roster in this harness holds none of
    them (measured 2026-11-29: a scripted ``write_sandbox_file`` is dropped as ``unregistered_tool_proposed``), so the
    review never reaches the router here. Its role claim is pinned in isolation
    (``test_agent_router_slots_1228.py``, ``FearAgent(...).review_code``), not by this gate;
  - the DM campaign (``DMRuntime._classify_choice``'s LLM fallback needs a DM campaign fixture and an oracle marker
    for its prompt), the sub-simulation agent, the agent pool's NPC turns, ExecAgent's dormant ``_worker_loop``,
    research mode and the foundry;
  - the stdin arm's paused free text to the AUT (the same AUT worker, by a different percept route).

RED ON MAIN (2026-11-29, origin/main 1013f644, a ``git archive`` copy run under a scratch HOME, with this file and this
harness's real-router mode adapted to main's primitives: main has no ``call_identity``, so the backend recorded
``utils.http.current_context()``'s ``agent_id`` and ``role``). 12 of 18 failed: (a) to (d) in all three arms; the
window/dual test and (e) passed there, (e) only because the adaptation names an unbound call ``<no context>``.
What the dispatches carried: every planning call, the AUT's AND the narrator's, carried ``agent_id="llm_worker"`` and
no role (``_call_llm_with_timeout`` re-bound the context from the request dict's ``"agent"`` key), so the two roles'
calls were indistinguishable by identity; every main-thread call (the manifest, the designer's pre-trigger, the story
narrator, the roundup) carried no context at all; ``call_accounting.snapshot()`` has no ``identities`` and the
provenance no ``aut_agent_id``.

DELETION PROBES (2026-11-29, a copy of this branch with its uncommitted work: ``git archive HEAD``, ``git diff HEAD |
git apply`` and the untracked files; the unmodified copy passed 18/18):
  - ``LLMWorker._run_request``'s ``context_scope(request.identity)`` removed (the pool job's identity re-entry):
    6 failed, (d) and (e) in all three arms. Every planning call, the AUT's and the narrator's, lands at
    ``agent_id="unattributed"`` (the AUT's at (``aut``, ``unattributed``) on its serial, not at ``sim_aut``). (a) to
    (c) stay green, because the role is bound by the component, not the thread: that independence is the design
    (§3.2).
  - the AUT's ``LLMWorker`` built with ``role=CallRole.NARRATOR`` (a wrong role literal, the residual §3.2 names):
    9 failed, (a), (c) and (d) in all three arms. Only the oracle, which reads prompts, not literals, catches it.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from tests.unit._orch_harness import RUN_SIDE, assert_this_checkout, run_arm

assert_this_checkout()

ARMS = ("identity_narrator", "identity_imagination", "identity_generative")
# The oracle's roles (``FakeRouter.classify``), as whose cognition each is. The designer is the AUT's imagination
# (``ImaginationTrigger``'s ``EntityDesigner``); the manifest, the story narrator and the roundup are the world (B0's
# decision D keeps world generation narrator).
ORACLE_ROLE = {
    "aut": "aut",
    "fear": "aut",
    "designer": "aut",
    "narrator": "narrator",
    "manifest": "narrator",
    "roundup": "narrator",
    "story_decide": "narrator",
    "story_generate": "narrator",
}
# The oracle's roles that are the AUT's PLANNING calls (its LLMWorker on the AUT loop).
AUT_PLANNING = "aut"
UNATTRIBUTED = "unattributed"
_RUNS: dict[str, dict[str, Any]] = {}


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, dict[str, Any]]:
    from maxim.models.language import call_accounting

    for arm in ARMS:
        if arm in _RUNS:
            continue
        run_arm(arm, Path(tmp_path_factory.mktemp(arm)), real_routers=True)
        side = RUN_SIDE[arm]["identity"]
        window, problems = call_accounting.delta(side["start"], side["end"])
        problems += call_accounting.window_problems(side["start"], side["end"], window)
        prov = side["report"]["provenance"]
        _RUNS[arm] = {
            "window": {s: r for s, r in window.items() if any(r["counts"].values())},
            "problems": problems,
            "records": side["records"],
            "builds": side["builds"],
            "unsorted": RUN_SIDE[arm]["unsorted"],
            "aut_serial": prov.get("aut_router_serial"),
            "language_serial": prov.get("language_router_serial"),
            "aut_id": prov.get("aut_agent_id"),
        }
    return _RUNS


def _counted(run: dict[str, Any]) -> Counter[tuple[int, str, str]]:
    """The window's per-identity dispatch counts, as (serial, role, agent_id) -> started."""
    out: Counter[tuple[int, str, str]] = Counter()
    for serial, r in run["window"].items():
        for (role, agent_id), counts in r["identities"].items():
            if counts["started"]:
                out[(serial, role, agent_id)] += counts["started"]
    return out


def _show(run: dict[str, Any]) -> str:
    return "\n".join(
        f"  serial={r['serial']} role={r['role']} agent_id={r['agent_id']} oracle={r['oracle']} "
        f"thread={r['thread']} head={r['head'][:60]!r}"
        for r in run["records"]
    )


@pytest.mark.parametrize("arm", ARMS)
def test_the_window_is_complete_and_dual(runs: dict[str, dict[str, Any]], arm: str) -> None:
    run = runs[arm]
    assert not run["problems"], run["problems"]
    assert run["records"], "no dispatch reached a backend: the gate would pass vacuously"
    assert run["aut_serial"] in run["builds"] and run["language_serial"] in run["builds"], run
    assert run["aut_serial"] != run["language_serial"], "not a dual-LLM run"
    assert set(run["window"]) <= set(run["builds"]), f"a router the run did not build was called: {run['window']}"


@pytest.mark.parametrize("arm", ARMS)
def test_a_every_counted_call_has_the_oracles_role(runs: dict[str, dict[str, Any]], arm: str) -> None:
    run = runs[arm]
    wrong = [r for r in run["records"] if r["oracle"] in ORACLE_ROLE and r["role"] != ORACLE_ROLE[r["oracle"]]]
    assert not wrong, "calls whose bound role is not the oracle's:\n" + _show({"records": wrong})
    seen = Counter((r["serial"], r["role"], r["agent_id"]) for r in run["records"])
    assert _counted(run) == seen, (
        f"the window's per-identity counts are not the dispatches the backend answered:\n"
        f"  counted={dict(_counted(run))}\n  answered={dict(seen)}\n{_show(run)}"
    )
    for serial, r in run["window"].items():
        assert r["counts"]["started"] == r["counts"]["success"], (serial, r["counts"])


@pytest.mark.parametrize("arm", ARMS)
def test_b_nothing_is_unattributed_or_unsorted(runs: dict[str, dict[str, Any]], arm: str) -> None:
    run = runs[arm]
    assert not [k for k in _counted(run) if k[1] == UNATTRIBUTED], f"unattributed roles: {dict(_counted(run))}"
    unsortable = [r for r in run["records"] if r["oracle"] not in ORACLE_ROLE]
    assert not unsortable, "calls the oracle cannot sort:\n" + _show({"records": unsortable})
    assert not run["unsorted"], run["unsorted"]
    assert {r["entry"] for r in run["records"]} == {"generate_json"}, _show(run)


@pytest.mark.parametrize("arm", ARMS)
def test_c_aut_calls_only_on_the_aut_serial(runs: dict[str, dict[str, Any]], arm: str) -> None:
    run = runs[arm]
    counted = _counted(run)
    off_serial = {k: n for k, n in counted.items() if k[1] == "aut" and k[0] != run["aut_serial"]}
    assert not off_serial, f"aut-role calls off the AUT's serial {run['aut_serial']}: {off_serial}"
    not_aut = {k: n for k, n in counted.items() if k[0] == run["aut_serial"] and k[1] != "aut"}
    assert not not_aut, f"non-aut calls on the AUT's serial {run['aut_serial']}: {not_aut}"
    assert any(k[0] == run["language_serial"] for k in counted), f"the narrator's router served nothing: {counted}"


@pytest.mark.parametrize("arm", ARMS)
def test_d_aut_planning_carries_the_stamped_aut_id(runs: dict[str, dict[str, Any]], arm: str) -> None:
    run = runs[arm]
    aut_id = run["aut_id"]
    assert aut_id, "the provenance stamps no aut_agent_id"
    planning = [r for r in run["records"] if r["oracle"] == AUT_PLANNING]
    assert planning, "the AUT made no planning call"
    wrong = [r for r in planning if r["agent_id"] != aut_id or r["serial"] != run["aut_serial"]]
    assert not wrong, f"AUT planning calls not at ({run['aut_serial']}, aut, {aut_id!r}):\n" + _show({"records": wrong})
    exact = run["window"].get(run["aut_serial"], {}).get("identities", {}).get(("aut", aut_id), {})
    assert exact.get("success", 0) >= 1, f"no success at the exact key (AUT serial, aut, {aut_id!r}): {run['window']}"
    as_other = {k: n for k, n in _counted(run).items() if k[2] == aut_id and k[1] != "aut"}
    assert not as_other, f"calls carrying the AUT's id with another role: {as_other}"


@pytest.mark.parametrize("arm", ARMS)
def test_e_no_call_is_unbound(runs: dict[str, dict[str, Any]], arm: str) -> None:
    run = runs[arm]
    unbound = [r for r in run["records"] if r["agent_id"] == UNATTRIBUTED]
    assert not unbound, "calls with no bound agent_id:\n" + _show({"records": unbound})


# ── B0b G5: the composed run's REPORT stamps the AUT-model verdict (docs/plans/baseline_floors_b0b_approach.md §7) ──
# The scripted backend is booked as the in-process llama backend over one scripted file (``_scripted_llama_backend``),
# so the report's join, the verdict and the record are the shipped code end to end; only answers and bytes are fake.
_B0B_RUNS: dict[str, dict[str, Any]] = {}


def _b0b_report(arm: str, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    if arm in _RUNS:  # the module fixture's arms already ran: read their reports
        return RUN_SIDE[arm]["identity"]["report"]
    if arm not in _B0B_RUNS:
        run_arm(arm, Path(tmp_path_factory.mktemp(arm)), real_routers=True)
        _B0B_RUNS[arm] = RUN_SIDE[arm]["identity"]["report"]
    return _B0B_RUNS[arm]


@pytest.mark.parametrize("arm", ARMS)
def test_b0b_the_dual_arms_reports_stamp_established(runs: dict[str, dict[str, Any]], arm: str) -> None:
    report = RUN_SIDE[arm]["identity"]["report"]
    prov = report["provenance"]
    assert prov["provenance_schema"] == 3
    assert (prov["aut_model_attribution"], prov["aut_model_attribution_reasons"]) == ("established", []), (
        report["finish_reason"],
        prov["aut_model_attribution_reasons"],
    )
    aut = prov["llm_calls"][str(prov["aut_router_serial"])]
    assert {e["identity_source"] for e in aut["entries"]} == {"local_file"}
    assert {(i["role"], i["agent_id"]) for i in aut["identities"]} <= {
        ("aut", prov["aut_agent_id"]),
        ("aut", "sim_orchestrator"),
    }


def test_b0b_a_single_model_arm_stamps_shared_router(tmp_path_factory: pytest.TempPathFactory) -> None:
    prov = _b0b_report("identity_shared", tmp_path_factory)["provenance"]
    assert prov["aut_router_serial"] == prov["language_router_serial"]
    assert prov["aut_model_attribution"] == "not_established"
    assert "shared_router" in prov["aut_model_attribution_reasons"]


def test_b0b_the_designer_on_the_narrators_router_stamps_aut_role_off_aut_router(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    prov = _b0b_report("identity_designer_swapped", tmp_path_factory)["provenance"]
    assert prov["aut_model_attribution"] == "not_established"
    assert "aut_role_off_aut_router" in prov["aut_model_attribution_reasons"], prov["aut_model_attribution_reasons"]
