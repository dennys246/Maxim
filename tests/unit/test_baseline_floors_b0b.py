"""Baseline floors B0b: the AUT-model attribution in a sim report and the evidence gate's recomputation of it
(docs/plans/baseline_floors_b0b_approach.md; decision I7 of #1227, owner decisions AT1–AT6, all (a)).

Guards here (the note's §7): G1 (one test per refusal, plus the clean case), G2 (the gate), G3 (writer, gate and
C4'' parity over a perturbation corpus, and the finish-set parity), G4 (committed schema-2 evidence re-judges as it
did; a schema-3 record judges as 3), G6 (the AUT serial comes from ``aut_router``), G9 (every active serial is
persisted), G10 (the three ``local_file`` holes), and AT4's salted hashes, two-process. G5 extends
``test_request_identity_composed_1227.py``; G7 and G8 are ``test_b0b_site_table.py``.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest

from maxim.models.language import call_accounting as CA
from maxim.runtime.server_chat_format import CHATML
from maxim.utils.file_digest import file_stat
from maxim.simulation import serving_provenance as SP

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))

import _evidence_records as R  # noqa: E402
import o19_verdict as V  # noqa: E402

AUT_ID = "sim_aut"
SHA = "a" * 64
WRITER_ONLY = {"aut_worker_router_mismatch"}


@pytest.fixture(autouse=True)
def _fresh_sim_registry(monkeypatch):
    monkeypatch.setattr(SP, "_ACTIVE", {})
    monkeypatch.setattr(SP, "_STARTS", {})


def _counts(started: int = 2, success: int = 2, exhausted: int = 0) -> dict[str, int]:
    return {"started": started, "success": success, "exhausted": exhausted, "budget_reject": 0, "raised": 0}


def _entry(**over) -> dict:
    return {
        "provider_key": "local",
        "model": "m",
        "backend_kind": "llama",
        "endpoint": "/models/m.gguf",
        "served_id": "",
        "quantization": None,
        "seed": None,
        "seed_honoured": True,
        "temp": 0.3,
        "n": 2,
        "identity": SHA,
        "identity_source": "local_file",
        "kv_quant": None,
        **over,
    }


def _clean() -> dict:
    """A persisted schema-3 record (the flat form the gate judges: provenance plus ``finish_reason``) that
    establishes the AUT's model: a dual run, the AUT's serial 2 serving only ``aut`` calls on one local file."""
    return {
        "provenance_schema": 3,
        "serving_captured": True,
        "sampling_complete": True,
        "concurrent_sims": False,
        "model_changed_during_run": False,
        "finish_reason": "completed",
        "scenario_sha256": "b" * 64,
        "session_index": 0,
        "language_profile": "narrator-model",
        "aut_profile": "aut-model",
        "language_router_serial": 1,
        "aut_router_serial": 2,
        "aut_agent_id": AUT_ID,
        "window_started_total": 5,
        "identity_hash_nonce": "0" * 32,
        "llm_calls": {
            "1": {
                "counts": _counts(3, 3),
                "entries": [_entry(n=3, backend_kind="peer", identity_source="server_reported", identity="narr")],
                "identities": [
                    {"role": "narrator", "agent_id": "#123", "counts": _counts(1, 1)},
                    {"role": "narrator", "agent_id": "sim_orchestrator", "counts": _counts(2, 2)},
                ],
            },
            "2": {
                "counts": _counts(2, 2),
                "entries": [_entry()],
                "identities": [{"role": "aut", "agent_id": AUT_ID, "counts": _counts(2, 2)}],
            },
        },
        "aut_model_attribution": "established",
        "aut_model_attribution_reasons": [],
    }


def _writer(sim: dict, *, match: bool = True) -> tuple[str, list[str]]:
    return SP.aut_attribution(sim, finish_reason=sim.get("finish_reason"), worker_router_match=match)


def _add_identity(sim: dict, serial: str, role: str, agent_id: str, outcome: str = "success") -> None:
    """One more dispatch on ``serial`` as (role, agent_id), counted on the router too, so it stays balanced."""
    r = sim["llm_calls"][serial]
    c = {k: 0 for k in ("started", "success", "exhausted", "budget_reject", "raised")}
    c["started"], c[outcome] = 1, 1
    r["identities"].append({"role": role, "agent_id": agent_id, "counts": c})
    r["counts"]["started"] += 1
    r["counts"][outcome] += 1
    if outcome == "success":
        r["entries"][0]["n"] += 1
    sim["window_started_total"] += 1


def _set(**kv):
    return lambda s: s.update(kv)


def _aut_entries(*entries):
    def mutate(s: dict) -> None:
        s["llm_calls"]["2"]["entries"] = list(entries)

    return mutate


def _no_aut_success(s: dict) -> None:
    for r in (s["llm_calls"]["2"], s["llm_calls"]["2"]["identities"][0]):
        r["counts"].update(success=0, exhausted=2)
    s["llm_calls"]["2"]["entries"] = []


def _unbalanced(s: dict) -> None:
    s["llm_calls"]["2"]["identities"][0]["counts"]["started"] += 1


def _drop_identities(s: dict) -> None:
    del s["llm_calls"]["1"]["identities"]


# name -> (mutation, the refusal it must produce). Each I7 clause, the sum balance, AT1 (attested, late, unhashed), AT2,
# AT6 (index 1 and None), the window flags and a non-citable finish (R2-DSF3's corpus).
CORPUS = {
    "not_captured": (_set(serving_captured=False), "serving_not_captured"),
    "window_incomplete": (_set(sampling_complete=False), "window_incomplete"),
    "concurrent": (_set(concurrent_sims=True), "concurrent_sims"),
    "model_changed": (_set(model_changed_during_run=True), "model_changed"),
    "model_change_unknown": (_set(model_changed_during_run=None), "model_changed"),
    "typed_abort": (_set(finish_reason="yielded"), "not_citable_finish"),
    "no_finish": (_set(finish_reason=None), "not_citable_finish"),
    "no_aut_router": (_set(aut_router_serial=None), "no_aut_router"),
    "shared_router": (_set(aut_router_serial=1), "shared_router"),
    "no_aut_id": (_set(aut_agent_id=None), "no_aut_agent_id"),
    "reserved_aut_id": (_set(aut_agent_id="sim_orchestrator"), "colliding_aut_agent_id"),
    "sub_aut_id": (_set(aut_agent_id="sim_sub_aut"), "colliding_aut_agent_id"),
    "hashed_looking_aut_id": (_set(aut_agent_id="#123"), "colliding_aut_agent_id"),
    "unattributed_on_narrator": (lambda s: _add_identity(s, "1", "unattributed", "unattributed"), "unattributed_call"),
    "narrator_on_aut_serial": (lambda s: _add_identity(s, "2", "narrator", "sim_orchestrator"), "non_aut_role_on_aut_router"),
    "aut_on_narrator_serial": (lambda s: _add_identity(s, "1", "aut", "sim_orchestrator"), "aut_role_off_aut_router"),
    "aut_id_as_npc": (lambda s: _add_identity(s, "1", "npc", AUT_ID), "aut_agent_id_non_aut_role"),
    "capped": (lambda s: _add_identity(s, "1", "narrator", "<other>"), "capped_agent_ids"),
    "unbalanced": (_unbalanced, "identity_counts_unbalanced"),
    "no_identities": (_drop_identities, "identity_counts_unbalanced"),
    "no_completed_dispatch": (_no_aut_success, "no_completed_aut_dispatch"),
    "two_models": (_aut_entries(_entry(n=1), _entry(n=1, identity="c" * 64)), "multiple_aut_identities"),
    "attested": (_aut_entries(_entry(backend_kind="peer", identity_source="server_reported", identity="q")), "aut_identity_attested"),
    "cloud": (_aut_entries(_entry(backend_kind="other", identity_source="provider_name", identity="m")), "aut_identity_attested"),
    "unhashed": (_aut_entries(_entry(identity_source="local_file_unhashed", identity=None)), "aut_identity_attested"),
    "late": (_aut_entries(_entry(identity_source="local_file_late")), "aut_identity_late"),
    "resumed": (_set(session_index=1), "prior_state"),
    "prior_unknown": (_set(session_index=None), "prior_state"),
}  # fmt: skip


def _mutated(name: str) -> dict:
    sim = _clean()
    CORPUS[name][0](sim)
    return sim


# ── G1: the writer's verdict, one test per refusal ───────────────────────────


def test_g1_the_clean_record_is_established() -> None:
    assert _writer(_clean()) == ("established", [])


@pytest.mark.parametrize("name", sorted(CORPUS))
def test_g1_each_refusal_is_found(name: str) -> None:
    value, reasons = _writer(_mutated(name))
    assert value == "not_established" and CORPUS[name][1] in reasons, reasons


def test_g1_the_worker_router_mismatch_is_writer_only() -> None:
    assert _writer(_clean(), match=False) == ("not_established", ["aut_worker_router_mismatch"])


def test_g1_every_refusal_is_reached_by_the_corpus() -> None:
    reached = {reason for _m, reason in CORPUS.values()} | WRITER_ONLY
    assert reached == {r.value for r in SP.AttributionRefusal}


def test_g1_reasons_are_listed_in_the_closed_order_and_every_one_found() -> None:
    sim = _mutated("concurrent")
    sim["session_index"] = 2
    sim["finish_reason"] = "error"
    assert _writer(sim)[1] == ["concurrent_sims", "not_citable_finish", "prior_state"]


# ── G3: writer, gate and C4'' agree; the finish sets agree ────────────────────


@pytest.mark.parametrize("name", ["clean", *sorted(CORPUS)])
def test_g3_writer_gate_and_c4_double_prime_recompute_the_same_refusals(name: str) -> None:
    sim = _clean() if name == "clean" else _mutated(name)
    writer = set(_writer(sim)[1]) - WRITER_ONLY
    assert writer == R.b0b_refusals(sim) == V._b0b_refused(sim), name


@pytest.mark.parametrize("name", ["clean", *sorted(CORPUS)])
def test_g3_a_stamped_established_fails_the_gate_and_c4_exactly_when_a_refusal_exists(name: str) -> None:
    sim = _clean() if name == "clean" else _mutated(name)
    j = R.Judgement(path="t")
    R.judge_b0b_attribution(sim, j, "sim")
    assert bool(j.reasons) == bool(R.b0b_refusals(sim)) == bool(V._b0b_problems(sim, "sim")), (name, j.reasons)


def test_g3_the_closed_sets_are_one_set_in_all_three() -> None:
    writer = [r.value for r in SP.AttributionRefusal]
    assert writer == list(R.B0B_REASONS) and set(writer) == V.B0B_REASONS
    assert SP.COLLIDING_AUT_AGENT_IDS == R.B0B_COLLIDING_IDS == V._B0B_COLLIDING
    assert {SP.ESTABLISHED, SP.NOT_ESTABLISHED} == R.B0B_VALUES == V.B0B_VALUES


def test_g3_the_writers_finish_set_is_the_gates() -> None:
    assert SP.FINISH_OK == R.FINISH_OK == V._B0B_FINISH_OK and SP.FINISH_OK_PREFIX == R.FINISH_OK_PREFIX
    corpus = [*R.FINISH_OK, "campaign_end:arena", "campaign_end:", "yielded", "error", "cancel", "stall", "", None, 3,
              "completed ", "COMPLETED", "planning_failed", "aut_died", "campaign_end"]  # fmt: skip
    for reason in corpus:
        sim = {**_clean(), "finish_reason": reason}
        assert SP.finish_ok(reason) == R.finish_ok(reason), reason
        assert ("not_citable_finish" in _writer(sim)[1]) == ("not_citable_finish" in V._b0b_refused(sim)), reason


# ── G2: the gate (judge_b0_fields, schema read from the executed commit) ──────


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgSign=false", *args],
        cwd=root, capture_output=True, text=True, check=True,
    ).stdout.strip()  # fmt: skip


def _commit_report(root: Path, body: str) -> str:
    path = root / R.PROVENANCE_SCHEMA_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body)
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "c")
    return _git(root, "rev-parse", "HEAD")


@pytest.fixture
def history(tmp_path):
    _git(tmp_path, "init", "-q", "-b", "main")
    two = _commit_report(tmp_path, "PROVENANCE_SCHEMA = 2\n")
    three = _commit_report(tmp_path, "PROVENANCE_SCHEMA = 3\n")
    return SimpleNamespace(root=tmp_path, two=two, three=three)


def _judge(history, sim: dict, executed: str) -> list[str]:
    j = R.Judgement(path="t")
    R.judge_b0_fields(sim, j, SimpleNamespace(repo=R.Repo(history.root), base=history.three), "sim", executed)
    return j.reasons


def test_g2_a_clean_established_schema_3_record_passes(history) -> None:
    assert _judge(history, _clean(), history.three) == []


def test_g2_established_with_an_unattributed_narrator_call_fails(history) -> None:
    assert any("gate finds" in r for r in _judge(history, _mutated("unattributed_on_narrator"), history.three))


def test_g2_a_schema_3_record_without_identities_fails(history) -> None:
    sim = _clean()
    for r in sim["llm_calls"].values():
        del r["identities"]
    sim.update(aut_model_attribution="not_established", aut_model_attribution_reasons=["identity_counts_unbalanced"])
    assert any("no identities" in r for r in _judge(history, sim, history.three))


@pytest.mark.parametrize(
    "mutate",
    [
        lambda s: s.pop("aut_agent_id"),  # refused through the recomputation (no_aut_agent_id), established kept
        lambda s: s.update(window_started_total=4),
        lambda s: s.update(aut_model_attribution="aut"),
        lambda s: s.update(aut_model_attribution_reasons=["made_up"]),
        lambda s: s.update(aut_model_attribution_reasons=["shared_router"]),  # established with a reason
        lambda s: s.update(aut_model_attribution="not_established"),  # no reason
        lambda s: s.update(aut_model_attribution_reasons=["shared_router", "shared_router"], aut_model_attribution="not_established"),
    ],
)  # fmt: skip
def test_g2_the_schema_3_shape_and_closed_sets_are_checked(history, mutate) -> None:
    sim = _clean()
    mutate(sim)
    assert _judge(history, sim, history.three)


def test_g2_a_schema_2_record_must_carry_the_literal(history) -> None:
    sim = {**_clean(), "provenance_schema": 2}
    assert _judge(history, sim, history.two)  # "established" at schema 2 fails
    sim["aut_model_attribution"] = "not_established"
    assert _judge(history, sim, history.two) == []


def test_g2_not_established_with_its_reasons_is_a_valid_record(history) -> None:
    sim = _mutated("attested")
    sim.update(aut_model_attribution="not_established", aut_model_attribution_reasons=["aut_identity_attested"])
    assert _judge(history, sim, history.three) == []


# ── G4: committed evidence re-judges as it did; a schema-3 record judges as 3 ─


def _committed_sims(exp: str) -> list[dict]:
    rows = (REPO / "docs/experiments/data" / exp / "rows.jsonl").read_text().splitlines()
    return [s for line in rows if line.strip() for s in (json.loads(line).get("sims") or [])]


@pytest.mark.parametrize("exp", ["63b_carried_recall", "63c_scripted_recall"])
def test_g4_committed_schema_2_records_rejudge_unchanged(exp: str) -> None:
    sims = _committed_sims(exp)
    assert sims and all(s.get("provenance_schema") == 2 for s in sims)
    assert [V.b0_problems(s, "sim") for s in sims] == [[] for _ in sims]


def test_g4_a_schema_3_established_record_judges_as_3_in_both_restatements(history) -> None:
    assert V.b0_problems(_clean(), "sim") == [] and _judge(history, _clean(), history.three) == []


# ── the writer, end to end: G6, G9, G10 ──────────────────────────────────────


def _router() -> SimpleNamespace:
    return SimpleNamespace(call_serial=CA.register_router(), wait_idle=lambda _t: True)


def _served(endpoint: str, *, kind: str = "llama", served_id: str = "", model: str = "m") -> CA.ServedCall:
    return CA.ServedCall(
        provider_key="local",
        model=model,
        backend_kind=kind,
        endpoint=endpoint,
        served_id=served_id,
        quantization=None,
        seed=None,
        seed_honoured=kind == "llama",
        temp=0.3,
        chat_format="chatml" if kind == "llama" else None,
        chat_format_source="profile" if kind == "llama" else "unknown",
    )


def _call(router, served, identity) -> None:
    CA.record_start(router.call_serial, identity)
    CA.record_outcome(router.call_serial, "success", served, identity)


def _run(aut, narr, *, aut_worker=None, finish="completed", token=None, extra=None):
    token = token if token is not None else SP.capture_serving_start()
    if extra:
        extra()
    return SP.serving_provenance(
        token,
        llm_worker=SimpleNamespace(router=narr),
        aut_worker=aut_worker if aut_worker is not None else SimpleNamespace(router=aut),
        llm_router=narr,
        aut_router=aut,
        finish_reason=finish,
        aut_agent_id=AUT_ID,
        resume=None,
        adopted=False,
        goal="g",
    )


def _loaded(tmp_path: Path, data: bytes = b"weights") -> str:
    from maxim.utils.file_digest import BackgroundDigest

    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(data)
    CA.record_load_digest(str(gguf), CA.new_load_serial(), BackgroundDigest(str(gguf)))
    return str(gguf)


def _two_role_run(tmp_path: Path, **kw):
    aut, narr = _router(), _router()
    gguf = _loaded(tmp_path)

    def calls() -> None:
        _call(aut, _served(gguf), ("aut", AUT_ID))
        _call(narr, _served("http://h:1/v1", kind="other", model="cloud"), ("narrator", "sim_orchestrator"))

    return aut, narr, _run(aut, narr, extra=calls, **kw)


def test_the_writer_establishes_a_clean_local_run_and_the_gate_agrees(tmp_path, history) -> None:
    aut, _narr, prov = _two_role_run(tmp_path)
    assert (prov["aut_model_attribution"], prov["aut_model_attribution_reasons"]) == ("established", [])
    (entry,) = prov["llm_calls"][str(aut.call_serial)]["entries"]
    assert entry["identity_source"] == "local_file" and entry["identity"] == hashlib.sha256(b"weights").hexdigest()
    sim = {**prov, "provenance_schema": 3, "finish_reason": "completed", "aut_agent_id": AUT_ID,
           "scenario_sha256": prov["scenario_sha256"], "language_profile": "x", "aut_profile": "y"}  # fmt: skip
    assert R.b0b_refusals(sim) == set() == V._b0b_refused(sim)
    json.dumps(prov)


def test_g6_the_aut_serial_comes_from_aut_router_and_a_swapped_worker_refuses(tmp_path) -> None:
    aut, narr = _router(), _router()
    prov = _run(aut, narr, aut_worker=SimpleNamespace(router=narr))
    assert prov["aut_router_serial"] == aut.call_serial != narr.call_serial
    assert prov["language_router_serial"] == narr.call_serial
    assert "aut_worker_router_mismatch" in prov["aut_model_attribution_reasons"]


def test_g6_an_uncaptured_report_stamps_its_reason() -> None:
    prov = SP.serving_provenance(
        None, llm_worker=None, aut_worker=None, llm_router=None, aut_router=None, finish_reason="completed",
        aut_agent_id=AUT_ID, resume=None, adopted=False, goal="",
    )  # fmt: skip
    assert prov["aut_model_attribution"] == "not_established"
    assert "serving_not_captured" in prov["aut_model_attribution_reasons"]


def test_g6_a_forgotten_router_or_finish_reason_is_a_type_error() -> None:
    import inspect

    from maxim.simulation.report import run_provenance

    for fn in (SP.serving_provenance, run_provenance):
        params = inspect.signature(fn).parameters
        for name in ("llm_router", "aut_router", "finish_reason"):
            assert params[name].kind is inspect.Parameter.KEYWORD_ONLY and params[name].default is params[name].empty


def test_g9_every_serial_with_window_activity_is_persisted(tmp_path) -> None:
    aut, narr, stray = _router(), _router(), _router()
    gguf = _loaded(tmp_path)

    def calls() -> None:
        _call(aut, _served(gguf), ("aut", AUT_ID))
        _call(stray, _served(gguf), ("aut", AUT_ID))  # a router no role holds: still persisted, and refused

    prov = _run(aut, narr, extra=calls)
    assert str(stray.call_serial) in prov["llm_calls"]
    assert sum(r["counts"]["started"] for r in prov["llm_calls"].values()) == prov["window_started_total"] == 2
    assert "aut_role_off_aut_router" in prov["aut_model_attribution_reasons"]


def test_g10_a_llama_file_changed_after_load_is_unhashed(tmp_path) -> None:
    aut, narr = _router(), _router()
    gguf = _loaded(tmp_path)

    def calls() -> None:
        _call(aut, _served(gguf), ("aut", AUT_ID))
        Path(gguf).write_bytes(b"swapped weights, a different size")

    prov = _run(aut, narr, extra=calls)
    (entry,) = prov["llm_calls"][str(aut.call_serial)]["entries"]
    assert entry["identity_source"] == "local_file_unhashed"
    assert "aut_identity_attested" in prov["aut_model_attribution_reasons"]


def test_g10_a_llama_entry_with_no_load_digest_is_unhashed(tmp_path) -> None:
    assert SP._llama_identity(str(tmp_path / "never-loaded.gguf"), None)["identity_source"] == "local_file_unhashed"


def test_g10_two_load_digests_that_disagree_are_unhashed(monkeypatch) -> None:
    digests = [SimpleNamespace(result=lambda _t: "a" * 64), SimpleNamespace(result=lambda _t: "b" * 64)]
    monkeypatch.setattr(CA, "load_digests", lambda _e: digests)
    assert SP._llama_identity("/m.gguf", None)["identity_source"] == "local_file_unhashed"
    monkeypatch.setattr(CA, "load_digests", lambda _e: digests[:1] * 2)
    assert SP._llama_identity("/m.gguf", None) == {
        "identity": "a" * 64,
        "identity_source": "local_file",
        "kv_quant": None,
    }


def test_g10_the_llama_backend_records_its_digest_at_load(tmp_path, monkeypatch) -> None:
    from maxim.models.language.llama_backend import _LlamaCppBackend

    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(b"loaded bytes")
    fake = SimpleNamespace(Llama=lambda **_k: object())
    monkeypatch.setattr("maxim.models.language.llama_backend.require_optional_dependency", lambda *a, **k: fake)
    monkeypatch.setattr(CA, "_load_digests_requested", True)  # a process that runs sims
    cfg = SimpleNamespace(model_path=str(gguf), n_ctx=512, model_base="", quantization=None, profile="p", seed=-1)
    backend = _LlamaCppBackend(cfg)
    assert backend._ensure()
    gguf.write_bytes(b"swapped after load, another size")  # a report-time hash would read these bytes
    (digest,) = CA.load_digests(str(gguf))
    assert digest.result(10) is None  # the file changed since LOAD: unhashed, never the new bytes


class _FakeSpawner:
    def __init__(self, path: Path) -> None:
        self.model_path = str(path)
        self.is_running = True
        self.base_url = "http://127.0.0.1:8100/v1"
        self.kv_cache_type = "q8_0"
        self.chat_format = CHATML
        # What LocalServerSpawner.start records just before Popen (B0b fold): the file the process was launched on.
        self.prelaunch_stat = file_stat(os.path.realpath(path))


def test_g10_an_owned_server_entry_must_serve_the_spawners_file() -> None:
    owned = {"root": "http://127.0.0.1:8100", "model_path": "/models/m.gguf", "identity": SHA,
             "identity_source": "local_file", "kv_quant": "q8_0", "chat_format": "chatml",
             "chat_format_source": "profile"}  # fmt: skip
    for served_id, joins in (("/models/m.gguf", True), ("/other/m.gguf", True), ("other.gguf", False), ("", False),
                             ("m-profile", False)):  # fmt: skip
        entry = {"backend_kind": "peer", "endpoint": "http://127.0.0.1:8100/v1", "served_id": served_id, "model": "x"}
        problem = SP._join_identity(entry, owned, {})
        assert (entry["identity_source"] == "local_file") is joins, served_id
        if not joins:  # stays the alias AND is named as an unverified join (the window loses B0 validity)
            assert entry["identity_source"] == "server_reported"
            assert problem and "unverified" in problem and "/models/m.gguf" in problem
        else:
            assert problem is None
    other = {"backend_kind": "peer", "endpoint": "http://10.0.0.9:8100/v1", "served_id": "x.gguf", "model": "x"}
    assert SP._join_identity(other, owned, {}) is None  # another server: no claim on the owned file


def test_g10_an_unverified_owned_join_makes_the_window_incomplete(tmp_path) -> None:
    from maxim.runtime import llm_server

    aut, narr = _router(), _router()
    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(b"owned")
    served = _served("http://127.0.0.1:8100/v1", kind="peer", served_id="someone-else.gguf")
    try:
        llm_server.set_active_spawner(_FakeSpawner(gguf))
        prov = _run(aut, narr, extra=lambda: _call(aut, served, ("aut", AUT_ID)))
    finally:
        llm_server.set_active_spawner(None)
    assert prov["sampling_complete"] is False
    assert any("unverified" in p for p in prov["sampling_problems"])
    assert "window_incomplete" in prov["aut_model_attribution_reasons"]


def test_g10_a_model_swapped_during_server_startup_is_late(tmp_path, monkeypatch) -> None:
    """Executor fold SF-1: the digest starts after the server is up; if the file (or its symlink) changed between the
    pre-launch stat and then, the digest reads a file the process may not have loaded: late, never local_file."""
    from maxim.runtime import llm_server

    monkeypatch.setattr(llm_server, "_digests_requested", True)
    a, b = tmp_path / "a.gguf", tmp_path / "b.gguf"
    a.write_bytes(b"launched on")
    b.write_bytes(b"swapped in during startup")
    link = tmp_path / "model.gguf"
    link.symlink_to(a)
    spawner = _FakeSpawner(link)  # pre-launch stat: a
    link.unlink()
    link.symlink_to(b)  # the swap, while the server loads
    try:
        llm_server.set_active_spawner(spawner)
        token = SP.capture_serving_start()
        owned, _ = SP._owned_identity(SP._STARTS[token]["spawner"])
    finally:
        llm_server.set_active_spawner(None)
    assert owned["identity_source"] == "local_file_late"
    spawner = _FakeSpawner(a)
    spawner.prelaunch_stat = None  # a spawner that took no pre-launch stat cannot claim at-spawn either
    try:
        llm_server.set_active_spawner(spawner)
        assert llm_server.active_spawner_digest_info()[1] is False
    finally:
        llm_server.set_active_spawner(None)


def test_g10_the_spawner_stats_its_model_before_it_launches(tmp_path, monkeypatch) -> None:
    from maxim.runtime import local_server_spawner as LSS

    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(b"weights")
    seen = {}

    def launch(_factory, **_k):
        seen["stat"] = spawner.prelaunch_stat  # what start() recorded before handing over the Popen
        return None  # "registry closed": start() returns without a process

    monkeypatch.setattr(LSS, "spawn_registered", launch)
    spawner = LSS.LocalServerSpawner(chat_format=CHATML, model_path=str(gguf), port=1)
    assert spawner.start(timeout_s=1) is None
    assert seen["stat"] == file_stat(str(gguf)) is not None


def test_g10_a_process_that_never_ran_a_sim_records_no_load_digest(tmp_path, monkeypatch) -> None:
    """Architecture fold SF-2: B0's rule, a process that never runs a sim never re-reads its GGUF (robot, console,
    the advisor). Its llama entries then join as local_file_unhashed (fail-closed)."""
    from maxim.models.language.llama_backend import _LlamaCppBackend

    gguf = tmp_path / "pre.gguf"
    gguf.write_bytes(b"pre-sim load")
    fake = SimpleNamespace(Llama=lambda **_k: object())
    monkeypatch.setattr("maxim.models.language.llama_backend.require_optional_dependency", lambda *a, **k: fake)
    monkeypatch.setattr(CA, "_load_digests_requested", False)
    cfg = SimpleNamespace(model_path=str(gguf), n_ctx=512, model_base="", quantization=None, profile="p", seed=-1)
    backend = _LlamaCppBackend(cfg)  # held: a collected backend's finalizer would drop a digest and pass vacuously
    assert backend._ensure()
    assert CA.load_digests(str(gguf)) == []
    assert SP._llama_identity(str(gguf), None)["identity_source"] == "local_file_unhashed"
    monkeypatch.setattr(CA, "_load_digests_requested", True)  # control: once a sim has started, a load records one
    again = _LlamaCppBackend(cfg)
    assert again._ensure() and len(CA.load_digests(str(gguf))) == 1


def test_starting_a_sim_requests_load_digests(monkeypatch) -> None:
    from maxim.runtime import llm_server

    monkeypatch.setattr(CA, "_load_digests_requested", False)
    monkeypatch.setattr(llm_server, "_digests_requested", False)
    SP.release_serving_start(SP.capture_serving_start())
    assert CA.load_digests_requested() is True


def test_every_load_is_kept_and_a_collected_backend_drops_its_digests(tmp_path) -> None:
    serial = CA.new_load_serial()
    first, second = SimpleNamespace(result=lambda _t: "a" * 64), SimpleNamespace(result=lambda _t: "b" * 64)
    CA.record_load_digest("/reloaded.gguf", serial, first)
    CA.record_load_digest("/reloaded.gguf", serial, second)  # the same instance reloads: both kept, they disagree
    assert CA.load_digests("/reloaded.gguf") == [first, second]
    assert SP._llama_identity("/reloaded.gguf", None)["identity_source"] == "local_file_unhashed"
    CA.mark_load_dead(serial)
    assert CA.load_digests("/reloaded.gguf") == [first, second]  # still readable until the next sim starts
    CA.prune_dead_load_digests()
    assert CA.load_digests("/reloaded.gguf") == []


def test_a_collected_llama_backend_keeps_its_digests_until_the_next_sim_starts(tmp_path) -> None:
    """A router (and its backend) collected mid-window must not take a digest its report reads (B0b review NIT): the
    finalizer only marks the backend dead, and the next sim's start capture prunes it."""
    import gc

    from maxim.models.language.llama_backend import _LlamaCppBackend

    backend = _LlamaCppBackend(SimpleNamespace(model_path="/gc.gguf"))
    digest = SimpleNamespace(result=lambda _t: "c" * 64)
    CA.record_load_digest("/gc.gguf", backend._load_serial, digest)
    del backend
    gc.collect()
    assert CA.load_digests("/gc.gguf") == [digest]  # mid-window: still there
    SP.release_serving_start(SP.capture_serving_start())  # the next sim starts
    assert CA.load_digests("/gc.gguf") == []


def test_g10_a_digest_started_after_spawn_is_late_b0_valid_and_refused(tmp_path, monkeypatch) -> None:
    from maxim.runtime import llm_server

    monkeypatch.setattr(llm_server, "_digests_requested", False)
    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(b"early")
    try:
        llm_server.set_active_spawner(_FakeSpawner(gguf))  # served before any sim asked for digests
        token = SP.capture_serving_start()
        owned, _ = SP._owned_identity(SP._STARTS[token]["spawner"])
    finally:
        llm_server.set_active_spawner(None)
    assert owned["identity_source"] == "local_file_late" and owned["identity"] == hashlib.sha256(b"early").hexdigest()
    j = R.Judgement(path="t")
    R.judge_b0_router({"counts": _counts(1, 1), "entries": [_entry(n=1, identity_source="local_file_late",
                      identity=owned["identity"])]}, j, "r")  # fmt: skip
    assert (
        j.reasons == []
        and V._b0_router_problems(
            {"counts": _counts(1, 1), "entries": [_entry(n=1, identity_source="local_file_late")]}, "r"
        )
        == []
    )
    assert "aut_identity_late" in _writer(_mutated("late"))[1]


def test_g10_a_server_spawned_by_an_earlier_sim_is_not_late(tmp_path, monkeypatch) -> None:
    from maxim.runtime import llm_server

    monkeypatch.setattr(llm_server, "_digests_requested", False)
    SP.release_serving_start(SP.capture_serving_start())  # an earlier sim in this process asked for digests
    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(b"later")
    try:
        llm_server.set_active_spawner(_FakeSpawner(gguf))
        token = SP.capture_serving_start()
        owned, _ = SP._owned_identity(SP._STARTS[token]["spawner"])
    finally:
        llm_server.set_active_spawner(None)
    assert owned["identity_source"] == "local_file"


# ── AT4: the persisted identities, and their salted hash across processes ─────


def test_at4_reserved_and_aut_ids_are_verbatim_others_hashed_and_sorted() -> None:
    ids = {
        ("npc", "goblin"): _counts(1, 1),
        ("aut", AUT_ID): _counts(2, 2),
        ("narrator", "sim_orchestrator"): _counts(),
    }
    rows = SP._persisted_identities(ids, aut_agent_id=AUT_ID, nonce="n1")
    shown = [(r["role"], r["agent_id"]) for r in rows]
    assert ("aut", AUT_ID) in shown and ("narrator", "sim_orchestrator") in shown
    (npc,) = [r for r in rows if r["role"] == "npc"]
    assert npc["agent_id"].startswith("#") and "goblin" not in json.dumps(rows)
    assert shown == sorted(shown)
    assert SP._persisted_identities(ids, aut_agent_id=AUT_ID, nonce="n2") != rows  # a per-record salt


def test_at4_the_nonce_comes_from_secrets_not_the_seed(tmp_path) -> None:
    import random

    state = random.getstate()
    try:
        random.seed(7)
        first = _two_role_run(tmp_path)[2]["identity_hash_nonce"]
        random.seed(7)
        second = _two_role_run(tmp_path)[2]["identity_hash_nonce"]
    finally:
        random.setstate(state)
    assert first != second and len(first) == 32


_HASH_SNIPPET = """
import json
from maxim.simulation.serving_provenance import _persisted_identities
counts = {"started": 1, "success": 1, "exhausted": 0, "budget_reject": 0, "raised": 0}
print(json.dumps(_persisted_identities({("npc", "goblin"): counts, ("npc", "orc"): counts}, aut_agent_id="sim_aut",
      nonce="fixed-nonce")))
"""


def test_at4_the_salted_hash_is_the_same_in_two_processes_with_different_hash_seeds() -> None:
    """CLAUDE.md: a value that crosses a persistence boundary is checked two-process with differing PYTHONHASHSEED (a
    same-process test passes over builtin ``hash()``)."""
    outs = []
    for seed in ("1", "2"):
        env = {**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": str(REPO / "src")}
        proc = subprocess.run(
            [sys.executable, "-c", textwrap.dedent(_HASH_SNIPPET)], capture_output=True, text=True, env=env, timeout=120
        )
        assert proc.returncode == 0, proc.stderr
        outs.append(json.loads(proc.stdout.strip().splitlines()[-1]))
    assert outs[0] == outs[1]


def test_the_mock_b0_fields_are_a_record_the_gate_reproduces() -> None:
    import o19_rerun as H

    for index in (0, 1):
        sim = {**H._mock_b0_fields(index, 3), "finish_reason": "completed"}
        found = R.b0b_refusals(sim)
        assert set(sim["aut_model_attribution_reasons"]) <= found | WRITER_ONLY
        assert V._b0b_problems(sim, "sim") == []


def test_the_projection_carries_what_the_gate_recomputes_from() -> None:
    import _provenance as P

    report = {"finish_reason": "completed", "provenance": copy.deepcopy(_clean())}
    row = P.sim_evidence("/tmp/s", report)
    assert R.b0b_refusals(row) == set()


def test_the_sub_aut_id_constant_is_the_reserved_one() -> None:
    from maxim.simulation.tools import SUB_SIM_AUT_AGENT_ID

    assert SUB_SIM_AUT_AGENT_ID in CA.CODE_RESERVED_AGENT_IDS


def test_the_sub_aut_id_is_reserved_so_it_never_caps() -> None:
    """``sim_sub_aut`` (a spawned sub-sim's AUT, owner decision A) keeps its own key past the per-serial cap."""
    router = _router()
    for i in range(CA.MAX_AGENT_IDS_PER_SERIAL):
        CA.record_start(router.call_serial, ("npc", f"npc-{i}"))
    CA.record_start(router.call_serial, ("aut", "sim_sub_aut"))
    CA.record_start(router.call_serial, ("npc", "one-too-many"))
    ids = CA.snapshot()[router.call_serial]["identities"]
    assert ("aut", "sim_sub_aut") in ids and ("npc", CA.OTHER_AGENT_ID) in ids
