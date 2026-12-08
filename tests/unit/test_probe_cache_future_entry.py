"""#1806 PR 1d-i review A1: a probe-cache entry stamped in the future is never fresh.

D22 keeps ``util/last_probe_status.json`` writable to the agent's file tools on the premise that every entry expires
within its TTL; a ``probed_at`` in the future would otherwise stay fresh forever and strip a remote route on every start.
"""

from __future__ import annotations

import time

import pytest

from maxim.runtime.probe_cache import is_fresh


def test_a_recent_entry_is_fresh() -> None:
    assert is_fresh({"probed_at": time.time() - 1.0}, 60.0)


def test_an_expired_entry_is_stale() -> None:
    assert not is_fresh({"probed_at": time.time() - 120.0}, 60.0)


@pytest.mark.parametrize("ahead_s", [5.0, 3600.0, 9e12])
def test_a_future_entry_is_never_fresh(ahead_s: float) -> None:
    assert not is_fresh({"probed_at": time.time() + ahead_s}, 600.0)


@pytest.mark.parametrize("value", [None, "1", True])
def test_a_malformed_stamp_is_stale(value: object) -> None:
    assert not is_fresh({"probed_at": value}, 60.0)
