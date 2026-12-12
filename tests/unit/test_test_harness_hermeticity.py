"""Executable contract for the default pytest process boundary."""

from __future__ import annotations

import os
from pathlib import Path


def test_user_state_and_cache_roots_are_session_isolated() -> None:
    """Default tests must not read or write the operator's home/cache state."""
    isolation_root = Path.home().parent

    assert isolation_root.name.startswith("maxim-tests-")
    assert "MAXIM_DATA_HOME" not in os.environ
    assert Path(os.environ["XDG_CONFIG_HOME"]).is_relative_to(isolation_root)
    assert Path(os.environ["XDG_CACHE_HOME"]).is_relative_to(isolation_root)
    # /etc is not under HOME: the host's tunnel config would make role detection resolve "leader" (2026-11-05).
    assert Path(os.environ["MAXIM_CLOUDFLARED_SYSTEM_DIR"]).is_relative_to(isolation_root)
    if not os.environ.get("MAXIM_RUN_MODEL_TESTS"):
        assert Path(os.environ["HF_HOME"]).is_relative_to(isolation_root)
        assert Path(os.environ["TORCH_HOME"]).is_relative_to(isolation_root)


def test_model_hubs_default_to_offline_mode() -> None:
    """An installed optional ML package must not authorize a network lookup."""
    if not os.environ.get("MAXIM_RUN_MODEL_TESTS"):
        assert os.environ["HF_HUB_OFFLINE"] == "1"
        assert os.environ["TRANSFORMERS_OFFLINE"] == "1"


def test_cost_tracker_default_state_uses_isolated_data_home() -> None:
    """Atexit cost persistence must stay inside the test-owned root."""
    from maxim.models.language.cost_tracker import CostTrackerConfig

    state_path = Path(CostTrackerConfig().state_path)
    assert state_path.is_relative_to(Path.home() / ".maxim")


def test_a_test_that_records_spend_on_the_default_ledger() -> None:
    """First half of a pair (file order): spend recorded through a default-config tracker reaches the session ledger.

    A tracker persists on its first ``record()``, and HOME is per process, so before the per-test ledger reset this
    $3 blocked every later ``LLMRouter`` in the session (18 order-dependent failures in a serial full suite).
    """
    from maxim.models.language.cost_tracker import CostTracker, CostTrackerConfig, ModelPricing

    tracker = CostTracker(pricing={"m": ModelPricing(3.0, 15.0, 0.3)}, config=CostTrackerConfig())
    tracker.record(provider="anthropic", model="m", input_tokens=1_000_000, output_tokens=0)
    assert Path(CostTrackerConfig().state_path).exists()


def test_the_next_test_starts_on_an_empty_default_ledger() -> None:
    """Second half: the spend the previous test persisted is gone, so a fresh tracker (and router) sees none."""
    from maxim.models.language.cost_tracker import CostTracker, CostTrackerConfig

    assert CostTracker(pricing={}, config=CostTrackerConfig()).get_totals()["daily"] == 0.0
