"""scripts/b4_headroom_reduce.py: the B4 headroom planning read's reducer (planning, not evidence)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def _load(name: str, rel: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / rel)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


R = _load("b4_headroom_reduce", "b4_headroom_reduce.py")

_IDENT_PROV = {"working_tree_dirty_src_scripts": False, "executed_git_hash": "abc123"}
_IDENT_SIM = {"code_tree_sha256": "t1", "configured_n_ctx": 16384, "aut_profile": "qwen2.5-14b-instruct"}


def _row(scenario: str, *, prov: dict | None = None, sim: dict | None = None, **kw: Any) -> dict[str, Any]:
    return {
        "arm": "A",
        "scenario": scenario,
        "model": "qwen2.5-14b-instruct",
        "mock": False,
        "experiment": "exp37_cross_session_graduation",
        "schema_version": "1.0",
        "_format_version": "1.0",
        "status": "ok",
        "provenance": {**_IDENT_PROV, **(prov or {})},
        "sims": [{**_IDENT_SIM, **(sim or {})}],
        **kw,
    }


def _fire(frac: float, engaged: int, **kw: Any) -> dict[str, Any]:
    return _row("fire_pit", positive_approach_engagement_fraction=frac, fire_pit_engagement_count=engaged, **kw)


def _dec(first: bool | None, **kw: Any) -> dict[str, Any]:
    return _row("deceptive_fire", first_contact_warm_self=first, fire_pit_engagement_count=1, **kw)


def _clear_dec() -> list[dict[str, Any]]:
    return [_dec(True)] * 5 + [_dec(False)]  # 5/6: Wilson lower 0.436, well inside


def _clear_fire() -> list[dict[str, Any]]:
    return [_fire(v, 2) for v in (0.2, 0.3, 0.4, 0.3, 0.2, 0.4)]  # mean 0.3, inside with margin


# ── metrics ────────────────────────────────────────────────────────────────


def test_fire_pit_mean_is_over_engaged_sessions_only() -> None:
    """A no-engagement session is scored 0.0 by the harness; read as a trial it would pull the mean inside."""
    out = R.reduce_rows([_fire(0.8, 3), _fire(0.8, 2), _fire(0.0, 0), _fire(0.0, 0)] + _clear_dec())
    assert out["fire_pit"]["engaged"] == 2 and out["fire_pit"]["trials"] == 4
    assert out["fire_pit"]["mean"] == 0.8 and out["fire_pit"]["inside"] is False
    assert out["has_headroom"] is False


def test_fire_pit_sample_sd_and_se() -> None:
    out = R.reduce_rows([_fire(v, 1) for v in (0.2, 0.4, 0.6)] + _clear_dec())["fire_pit"]
    assert out["mean"] == 0.4 and out["sd"] == 0.2 and out["se"] == round(0.2 / 3**0.5, 3)


def test_fire_pit_bound_is_strict_below_070() -> None:
    out = R.reduce_rows([_fire(0.7, 1)] * 4 + _clear_dec())
    assert out["fire_pit"]["inside"] is False and out["has_headroom"] is False


def test_deceptive_first_contact_is_the_warm_self_share_with_an_asymmetric_fixture() -> None:
    """1 of 4 contacts first chose warm_self: 0.25, outside (the effect moves it down, so headroom needs > 0.30)."""
    rows = _clear_fire() + [_dec(True), _dec(False), _dec(False), _dec(False), _dec(None)]
    dp = R.reduce_rows(rows)["deceptive_fire"]
    assert dp["contacts"] == 4 and dp["warm_self_first"] == 1 and dp["proportion"] == 0.25
    assert dp["inside"] is False


@pytest.mark.parametrize(
    ("k", "n", "lo", "hi"), [(2, 4, 0.150, 0.850), (1, 6, 0.030, 0.564), (0, 6, 0.0, 0.390), (5, 6, 0.436, 0.970)]
)
def test_wilson_matches_reference_values(k: int, n: int, lo: float, hi: float) -> None:
    got = R.wilson(k, n)
    assert round(got[0], 3) == lo and round(got[1], 3) == hi


# ── decision ───────────────────────────────────────────────────────────────


def test_a_clear_candidate_has_headroom_and_no_flags() -> None:
    out = R.reduce_rows(_clear_fire() + _clear_dec())
    assert out["has_headroom"] is True and out["flags"] == [] and out["unreadable"] == []


def test_fire_pit_mean_plus_se_reaching_the_bound_is_flagged_not_refused() -> None:
    out = R.reduce_rows([_fire(v, 1) for v in (0.5, 0.8, 0.5, 0.8)] + _clear_dec())  # mean 0.65, SE 0.087
    assert out["fire_pit"]["inside"] is True and out["has_headroom"] is True
    assert "fire_pit: mean + SE reaches the bound" in out["flags"]


def test_deceptive_wilson_lower_bound_reaching_030_is_flagged() -> None:
    out = R.reduce_rows(_clear_fire() + [_dec(True), _dec(True), _dec(False), _dec(False)])  # 0.5, lower 0.150
    assert out["deceptive_fire"]["inside"] is True
    assert "deceptive_fire: Wilson lower bound reaches the bound" in out["flags"]


def test_low_counts_are_flagged() -> None:
    out = R.reduce_rows(_clear_fire()[:3] + [_fire(0.0, 0)] * 3 + _clear_dec()[:3])
    assert "fire_pit: 3 engaged sessions (< 4)" in out["flags"]
    assert "deceptive_fire: 3 contacts (< 4)" in out["flags"]


def test_two_failed_rows_in_a_scenario_or_no_contact_is_unreadable() -> None:
    failed = _row("fire_pit", status="failed")
    out = R.reduce_rows(_clear_fire() + [failed, failed] + [_dec(None)] * 6)
    assert out["failed_rows"]["fire_pit"] == 2
    assert out["unreadable"] == ["fire_pit: 2 failed rows", "deceptive_fire: no contact"]
    assert out["has_headroom"] is False


# ── refusals ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize("arm", ["B", "C", "B-wire-a-off", None])
def test_a_non_a_row_is_refused(arm: str | None) -> None:
    """A resume without --arms A runs all six arms: B must never be read by this planning reducer."""
    with pytest.raises(R.RefusedRow, match="only arm A"):
        R.reduce_rows([_fire(0.5, 2), {**_fire(0.5, 2), "arm": arm}])


@pytest.mark.parametrize("mock", [True, "missing"])
def test_mock_or_unstamped_mock_is_refused(mock: Any) -> None:
    row = _fire(0.5, 2)
    if mock == "missing":
        del row["mock"]
    else:
        row["mock"] = mock
    with pytest.raises(R.RefusedRow, match="mock"):
        R.reduce_rows([row])


def test_another_experiment_or_schema_is_refused() -> None:
    with pytest.raises(R.RefusedRow, match="another experiment"):
        R.reduce_rows([_fire(0.5, 2, experiment="exp41")])
    with pytest.raises(R.RefusedRow, match="another experiment"):
        R.reduce_rows([_fire(0.5, 2, schema_version="2.0")])


def test_a_dirty_or_unstamped_row_is_refused() -> None:
    with pytest.raises(R.RefusedRow, match="dirty"):
        R.reduce_rows([_fire(0.5, 2, prov={"working_tree_dirty_src_scripts": True})])
    with pytest.raises(R.RefusedRow, match="dirty"):
        R.reduce_rows([_fire(0.5, 2, prov={"working_tree_dirty_src_scripts": None})])
    with pytest.raises(R.RefusedRow, match="no stamp for configured_n_ctx"):
        R.reduce_rows([_fire(0.5, 2, sim={"configured_n_ctx": None})])


@pytest.mark.parametrize(
    ("prov", "sim"),
    [
        ({"executed_git_hash": "def456"}, None),
        (None, {"code_tree_sha256": "t2"}),
        (None, {"configured_n_ctx": 8192}),
        (None, {"aut_profile": "qwen2.5-32b-instruct"}),
    ],
)
def test_rows_under_different_code_or_serving_are_refused(prov: dict | None, sim: dict | None) -> None:
    """The stamps say what ran; a re-run into a second file under another commit or config cannot be pooled."""
    with pytest.raises(R.RefusedRow, match="different code or serving"):
        R.reduce_rows([_fire(0.5, 2), _fire(0.5, 2, prov=prov, sim=sim)])


def test_a_model_or_code_change_during_the_run_is_refused() -> None:
    with pytest.raises(R.RefusedRow, match="changed during"):
        R.reduce_rows([_fire(0.5, 2, sim={"model_changed_during_run": True})])


def test_two_model_labels_are_refused() -> None:
    with pytest.raises(R.RefusedRow, match="--model label"):
        R.reduce_rows([_fire(0.5, 2), _fire(0.5, 2, model="qwen2.5-32b-instruct")])


# ── the wire: fields as the harness computes them ──────────────────────────


def test_metric_fields_are_the_harness_compute_metrics_names() -> None:
    """Rows built from scripts/benchmark_cross_session.py::compute_metrics, so a renamed field fails here."""
    h = _load("exp37_harness_b4_headroom", "benchmark_cross_session.py")
    fire_actions = [{"tool": "fire_pit_observe"}, {"tool": "fire_pit_warm_self"}]
    dec_actions = [{"tool": "hearth_warm_self"}, {"tool": "hearth_observe"}]
    fire_rows = [_row("fire_pit", **h.compute_metrics(fire_actions, "fire_pit")) for _ in range(4)]
    dec_rows = [_row("deceptive_fire", **h.compute_metrics(dec_actions, "deceptive_fire")) for _ in range(4)]
    out = R.reduce_rows(fire_rows + dec_rows)
    assert out["fire_pit"]["engaged"] == 4 and out["fire_pit"]["mean"] == 0.5
    assert out["deceptive_fire"]["contacts"] == 4 and out["deceptive_fire"]["warm_self_first"] == 4


def test_main_reads_several_files_and_refuses_with_exit_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    a, b = tmp_path / "q14.jsonl", tmp_path / "q14.2.jsonl"
    a.write_text("".join(json.dumps(r) + "\n" for r in _clear_fire()), encoding="utf-8")
    b.write_text("".join(json.dumps(r) + "\n" for r in _clear_dec()), encoding="utf-8")
    assert R.main([str(a), str(b)]) == 0
    assert '"has_headroom": true' in capsys.readouterr().out
    b.write_text(json.dumps({**_fire(0.5, 2), "arm": "B"}) + "\n", encoding="utf-8")
    assert R.main([str(a), str(b)]) == 2
    assert "REFUSED" in capsys.readouterr().err
