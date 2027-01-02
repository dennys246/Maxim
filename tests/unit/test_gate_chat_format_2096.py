"""The evidence gate and the campaign judge read the report's chat format (#2096, schema 6).

Both restatements must give the same answer on every case, and records from before schema 6 must judge as they did.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from maxim.models.language import call_accounting as CA
from maxim.simulation import serving_provenance as SP

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "tests" / "unit"))

import _evidence_records as R  # noqa: E402
import o19_verdict as V  # noqa: E402
import test_baseline_floors_b0b as B  # noqa: E402

FILE = {"chat_format": "chat_template.default", "chat_format_source": "model_file"}
UNKNOWN = {"chat_format": None, "chat_format_source": "unknown"}
DROP = object()


def _record(aut: dict | None = None, narrator: dict | None = None, schema: int = 6) -> dict:
    """A clean established record: the agent on a hashed local file, the narrator on a server Maxim did not start."""
    sim = B._clean()
    sim["provenance_schema"] = schema
    sim["run_evidence"] = {
        **dict.fromkeys(R.RUN_EVIDENCE_KEYS),
        "channels": dict.fromkeys(R.RUN_EVIDENCE_CHANNEL_KEYS),
        "diagnostics": {},
    }
    for serial, fields in (("1", {**UNKNOWN, **(narrator or {})}), ("2", {**FILE, **(aut or {})})):
        entry = sim["llm_calls"][serial]["entries"][0]
        entry.update(fields)
        for key in [k for k, x in entry.items() if x is DROP]:
            del entry[key]
    return sim


def _gate(sim: dict, monkeypatch, *, writes: int = 6) -> list[str]:
    """``judge_b0_fields`` for a record whose executed code writes ``writes``."""
    monkeypatch.setattr(R, "provenance_schema_anchor", lambda repo, base: None)
    ctx = SimpleNamespace(repo=SimpleNamespace(blob=lambda *a: f"PROVENANCE_SCHEMA = {writes}\n".encode()), base="b")
    j = R.Judgement(path="t")
    R.judge_b0_fields(sim, j, ctx, "sim", "c" * 40)
    return j.reasons


GOOD = {
    "model_file": {},
    "folded": {"aut": {"chat_format": "/x:abc", "chat_format_source": "model_file_folded"}},
    "profile": {"aut": {"chat_format": "chatml", "chat_format_source": "profile"}},
    "default": {"aut": {"chat_format": "chatml", "chat_format_source": "default"}},
    "late_hash": {"narrator": {**FILE, "identity": "d" * 64, "identity_source": "local_file_late"}},
    "narrator_prompted_by_maxim": {"narrator": {"chat_format": "chatml", "chat_format_source": "profile"}},
}
BAD = {
    "no_source": ({"aut": {"chat_format_source": DROP}}, "chat_format_source None"),
    "made_up_source": ({"aut": {"chat_format_source": "guess"}}, "chat_format_source 'guess'"),
    "unhashable_source": ({"aut": {"chat_format_source": ["model_file"]}}, "chat_format_source"),
    "no_format": ({"aut": {"chat_format": DROP}}, "no chat_format"),
    "empty_format": ({"aut": {"chat_format": ""}}, "no chat_format"),
    "non_string_format": ({"aut": {"chat_format": 3}}, "no chat_format"),
    "unknown_on_a_hashed_file": ({"aut": UNKNOWN}, "hashed local file"),
    "unknown_that_names_a_format": ({"narrator": {"chat_format": "chatml"}}, "unknown"),
    "unknown_without_the_field": ({"narrator": {"chat_format": DROP}}, "unknown"),
    "file_format_unhashed_server": ({"narrator": FILE}, "not hashed"),
    # A Hugging Face model that used its tokenizer's own template (#2106): the writer can stamp this one, but nothing
    # hashed its files, so it is no evidence.
    "tokenizer_template": (
        {"narrator": {**FILE, "identity": "Org/A", "identity_source": "provider_name"}},
        "not hashed",
    ),
}


@pytest.mark.parametrize("name", sorted(GOOD))
def test_a_record_the_writer_can_stamp_passes_both(name: str, monkeypatch) -> None:
    sim = _record(**GOOD[name])
    assert _gate(sim, monkeypatch) == []
    assert V.b0_problems(sim, "sim") == []


@pytest.mark.parametrize("name", sorted(BAD))
def test_a_record_that_proves_no_format_fails_both(name: str, monkeypatch) -> None:
    fields, why = BAD[name]
    sim = _record(**fields)
    gate, judge = _gate(sim, monkeypatch), V.b0_problems(sim, "sim")
    assert any(why in r for r in gate), gate
    assert any(why in r for r in judge), judge


@pytest.mark.parametrize("name", sorted(BAD))
def test_a_schema_5_record_judges_as_it_did(name: str, monkeypatch) -> None:
    sim = _record(**BAD[name][0], schema=5)
    assert _gate(sim, monkeypatch, writes=5) == []
    assert V.b0_problems(sim, "sim") == []


def test_a_schema_5_record_carries_neither_field_and_passes(monkeypatch) -> None:
    drop = {"chat_format": DROP, "chat_format_source": DROP}
    sim = _record(drop, drop, schema=5)
    assert _gate(sim, monkeypatch, writes=5) == [] == V.b0_problems(sim, "sim")


@pytest.mark.parametrize("field", ["chat_format", "chat_format_source"])
def test_two_formats_on_the_agents_router_are_not_one_model(field: str) -> None:
    sim = _record()
    entries = sim["llm_calls"]["2"]["entries"]
    other = {"chat_format": "chatml", "chat_format_source": "profile"}[field]
    entries[:] = [{**entries[0], "n": 1}, {**entries[0], "n": 1, field: other}]
    want = {"multiple_aut_identities"}
    assert set(SP.aut_attribution(sim, finish_reason="completed", worker_router_match=True)[1]) == want
    assert R.b0b_refusals(sim) == want == V._b0b_refused(sim)


def test_the_restated_names_are_the_writers() -> None:
    assert R.CHAT_FORMAT_SOURCES == V.CHAT_FORMAT_SOURCES == CA.CHAT_FORMAT_SOURCES
    assert R.ONE_MODEL_FIELDS == V.ONE_MODEL_FIELDS == SP._ONE_MODEL_FIELDS
    assert R.CHAT_FORMAT_FILE_SOURCES == V.CHAT_FORMAT_FILE_SOURCES < CA.CHAT_FORMAT_SOURCES
