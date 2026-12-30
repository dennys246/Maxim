"""Choosing a second leader without a model must not keep the first leader's ``remote_model`` (#2078), from the CLI
(``maxim peer connect``) and from the Console (``apply_mesh_setup``). The same leader chosen again keeps its model."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from maxim.runtime.config_writer import apply_mesh_setup

A = "https://a.example/v1"
B = "https://b.example/v1"


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for name in ("MAXIM_LANE_LARGE_REMOTE_URL", "MAXIM_LANE_LARGE_REMOTE_MODEL", "MAXIM_LLM_PROFILE", "MAXIM_ROLE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MAXIM_SKIP_REMOTE_PROBE", "1")


def _console(url: str, model: str | None) -> None:
    apply_mesh_setup(url, "key-aaaaaaaaaaaaaaaa", remote_model=model)


def _cli(url: str, model: str | None) -> None:
    from maxim.peer.cli import _write_lane_to_config_json

    _write_lane_to_config_json(url, "key-aaaaaaaaaaaaaaaa", model, False)


def _large() -> dict:
    from maxim.runtime.config_loader import config_path

    return json.loads(Path(config_path()).read_text())["lanes"]["large"]


def _projected_model() -> str | None:
    """The model name the lane projection hands the large lane (``lane_backends._project_lane_tier``)."""
    from maxim.runtime.config_loader import load_config
    from maxim.runtime.lane_backends import _project_lane_tier

    import os

    _project_lane_tier("large", load_config(), None)
    return os.environ.get("MAXIM_LANE_LARGE_REMOTE_MODEL")


@pytest.fixture(params=[_console, _cli], ids=["console", "cli"])
def choose(request):
    return request.param


def test_a_second_leader_without_a_model_drops_the_first_ones(choose, monkeypatch) -> None:
    choose(A, "model-a")
    choose(B, None)
    assert "remote_model" not in _large()
    assert _large()["remote_url"] == B
    monkeypatch.delenv("MAXIM_LANE_LARGE_REMOTE_MODEL", raising=False)
    assert _projected_model() is None


def test_a_model_given_is_saved(choose) -> None:
    choose(A, "model-a")
    choose(B, "model-b")
    assert _large()["remote_model"] == "model-b"


@pytest.mark.parametrize(
    "again",
    [A, A + "/", "https://a.example", "HTTPS://A.example/v1", " https://a.example/v1"],
    ids=["same", "trailing-slash", "no-v1", "case", "space"],
)
def test_the_same_leader_chosen_again_keeps_its_model(choose, again) -> None:
    """Choosing it again, for example to paste a new key, keeps the model, however the address is spelled."""
    choose(A, "model-a")
    choose(again, None)
    assert _large()["remote_model"] == "model-a"


def test_a_key_pasted_in_the_console_keeps_the_model_peer_connect_saved() -> None:
    """``maxim peer connect`` saves ``<url>/v1``; the Console saves the URL as typed (review round)."""
    _cli("https://a.example", "model-a")
    _console("https://a.example", None)
    assert _large()["remote_model"] == "model-a"
