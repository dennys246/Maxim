"""Tests for _maybe_pin_pre_upgrade_profile, the one-time pre-upgrade pin (peer_leader_flexibility_plan F0.3).

Dormant since 2026-12-30 (owner decision, #2075 review): the pin guessed "this machine ran a version from before
P4a" from util/ having files, which the current version writes too, so it pinned new GPU installs to
llama-2-13b-chat for good. It now only writes its marker and never pins:
- an existing install with a GPU (the case it used to pin) is not pinned, and the marker is written
- an existing marker is left as it is
- a data home that cannot be made does not stop the build

The frozen pre-P4a table and its picker stay as a historical record, unread.
"""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from maxim.runtime.lane_backends import (
    _maybe_pin_pre_upgrade_profile,
    _pick_pre_upgrade_infer_profile,
    _PRE_P4A_INFER_VRAM_TIERS,
)


@pytest.fixture(autouse=True)
def _isolate_llm_profile_env():
    """The pin used to set MAXIM_LLM_PROFILE; a regression would leak it into later tests. Save + restore."""
    saved = os.environ.pop("MAXIM_LLM_PROFILE", None)
    try:
        yield
    finally:
        os.environ.pop("MAXIM_LLM_PROFILE", None)
        if saved is not None:
            os.environ["MAXIM_LLM_PROFILE"] = saved


def _prepare_existing_install(tmp_path: Path) -> Path:
    """Fake a machine that has run Maxim before: util/ exists with at least one file."""
    home = tmp_path / "dot_maxim"
    util = home / "util"
    util.mkdir(parents=True)
    (util / "some_prior_state.txt").write_text("anything")
    return home


class TestPreUpgradeProfilePick:
    def test_14gb_picks_llama_13b(self):
        assert _pick_pre_upgrade_infer_profile(14.0) == "llama-2-13b-chat"

    def test_8gb_picks_llama_8b(self):
        assert _pick_pre_upgrade_infer_profile(8.0) == "llama-3-8b-instruct"

    def test_4gb_picks_mistral(self):
        assert _pick_pre_upgrade_infer_profile(4.0) == "mistral-7b-instruct-v0.2"

    def test_below_4gb_falls_to_smollm(self):
        assert _pick_pre_upgrade_infer_profile(2.0) == "smollm-1.7b-instruct"

    def test_frozen_table_shape(self):
        """Drift guard: the frozen table MUST NOT be modified when
        _INFER_VRAM_TIERS in lane_models.py changes. This test asserts
        the exact values so any accidental drift produces a loud failure
        with a clear error message."""
        assert _PRE_P4A_INFER_VRAM_TIERS == (
            (14.0, "llama-2-13b-chat"),
            (8.0, "llama-3-8b-instruct"),
            (4.0, "mistral-7b-instruct-v0.2"),
            (0.0, "smollm-1.7b-instruct"),
        )


class TestDormantPin:
    def test_an_existing_install_with_a_gpu_is_not_pinned(self, tmp_path):
        """The case the pin used to fire on: util/ with content, no marker, no persisted model, a CUDA GPU."""
        home = _prepare_existing_install(tmp_path)
        write_called = MagicMock()
        with (
            patch("maxim.runtime.lane_backends._read_persisted_model", return_value=None),
            patch("maxim.runtime.lane_backends._write_persisted_model", side_effect=write_called),
            patch("maxim.utils.paths.data_home", return_value=home),
        ):
            _maybe_pin_pre_upgrade_profile()

        write_called.assert_not_called()
        assert "MAXIM_LLM_PROFILE" not in os.environ
        assert (home / "util" / "tier_pinned_at_upgrade").exists()

    def test_an_existing_marker_is_left_as_it_is(self, tmp_path):
        home = _prepare_existing_install(tmp_path)
        marker = home / "util" / "tier_pinned_at_upgrade"
        marker.write_text("kept")
        with patch("maxim.utils.paths.data_home", return_value=home):
            _maybe_pin_pre_upgrade_profile()
        assert marker.read_text() == "kept"

    def test_a_data_home_that_cannot_be_made_does_not_stop_the_build(self):
        with patch("maxim.utils.paths.data_home", side_effect=OSError("read-only file system")):
            _maybe_pin_pre_upgrade_profile()
        assert "MAXIM_LLM_PROFILE" not in os.environ

    def test_a_util_dir_that_cannot_be_searched_does_not_stop_the_build(self, tmp_path):
        """``Path.exists`` raises PermissionError on EACCES (3.12+); the marker is a record and never aborts a build."""
        home = _prepare_existing_install(tmp_path)
        with (
            patch("maxim.utils.paths.data_home", return_value=home),
            patch.object(Path, "exists", side_effect=PermissionError("search denied")),
        ):
            _maybe_pin_pre_upgrade_profile()
        assert "MAXIM_LLM_PROFILE" not in os.environ
