"""scripts/b4_headroom_reduce.py: the B4 headroom planning read's reducer (planning, not evidence)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

_PATH = Path(__file__).resolve().parents[2] / "scripts" / "b4_headroom_reduce.py"
_spec = importlib.util.spec_from_file_location("b4_headroom_reduce", _PATH)
assert _spec is not None and _spec.loader is not None
reduce_mod = importlib.util.module_from_spec(_spec)
sys.modules["b4_headroom_reduce"] = reduce_mod
_spec.loader.exec_module(reduce_mod)


def _fire(frac: float, engaged: int, **kw: Any) -> dict[str, Any]:
    return {
        "arm": "A",
        "scenario": "fire_pit",
        "model": "qwen2.5-14b-instruct",
        "positive_approach_engagement_fraction": frac,
        "fire_pit_engagement_count": engaged,
        **kw,
    }


def _dec(first: bool | None, **kw: Any) -> dict[str, Any]:
    return {
        "arm": "A",
        "scenario": "deceptive_fire",
        "model": "qwen2.5-14b-instruct",
        "first_contact_warm_self": first,
        **kw,
    }


def test_fire_pit_mean_is_over_engaged_sessions_only() -> None:
    """A no-engagement session is scored 0.0 by the harness; read as a trial it would pull the mean inside."""
    out = reduce_mod.reduce_rows([_fire(0.8, 3), _fire(0.8, 2), _fire(0.0, 0), _fire(0.0, 0)])
    assert out["fire_pit"]["engaged"] == 2 and out["fire_pit"]["trials"] == 4
    assert out["fire_pit"]["mean"] == 0.8 and out["fire_pit"]["inside"] is False


def test_deceptive_first_contact_proportion_and_wilson_interval() -> None:
    rows = [_dec(True), _dec(False), _dec(False), _dec(True), _dec(None)]
    dp = reduce_mod.reduce_rows(rows)["deceptive_fire"]
    assert dp["contacts"] == 4 and dp["warm_self_first"] == 2 and dp["proportion"] == 0.5
    lo, hi = dp["wilson95"]
    assert lo < 0.5 < hi and dp["inside"] is True
    assert dp["interval_crosses_bound"] is True, "n = 4 cannot exclude 0.30"


@pytest.mark.parametrize("arm", ["B", "C", "B-wire-a-off"])
def test_a_non_a_row_is_refused(arm: str) -> None:
    """A resume without --arms A runs all six arms: B must never be read by this planning reducer."""
    with pytest.raises(reduce_mod.RefusedRow, match="only arm A"):
        reduce_mod.reduce_rows([_fire(0.5, 2), {**_fire(0.5, 2), "arm": arm}])


def test_mock_and_mixed_model_rows_are_refused() -> None:
    with pytest.raises(reduce_mod.RefusedRow, match="mock"):
        reduce_mod.reduce_rows([_fire(0.5, 2, mock=True)])
    with pytest.raises(reduce_mod.RefusedRow, match="more than one model"):
        reduce_mod.reduce_rows([_fire(0.5, 2), _fire(0.5, 2, model="qwen2.5-32b-instruct")])


def test_failed_rows_are_counted_not_read_and_headers_skipped() -> None:
    rows = [
        {"record_kind": "harness_header", "arm": None},
        _fire(0.4, 2),
        {"arm": "A", "scenario": "fire_pit", "model": "qwen2.5-14b-instruct", "status": "failed"},
    ]
    out = reduce_mod.reduce_rows(rows)
    assert out["failed_rows"] == {"fire_pit": 1} and out["fire_pit"]["trials"] == 1


def test_main_refuses_with_exit_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    p = tmp_path / "x.jsonl"
    p.write_text(json.dumps({**_fire(0.5, 2), "arm": "B"}) + "\n", encoding="utf-8")
    assert reduce_mod.main([str(p)]) == 2
    assert "REFUSED" in capsys.readouterr().err
