"""#1806 PR 1d: ``util/device_state.json``, a pinned identity's last verified address (§4.2's second candidate)."""

from __future__ import annotations

import json

import pytest

from maxim.exceptions import DeviceIdentityMismatch, DeviceUnreachable
from maxim.hardware import device_state
from maxim.hardware.devices_types import DevicePin

from .test_1806_pr1b_identity import OTHER, PIN, ROBOT_IP, _connect, _mini, _pinned, _rest
from .test_1806_pr1b_identity import sdk as sdk  # noqa: F401  (the fixture, shared)

CACHED_IP = "192.0.2.63"


@pytest.fixture
def state_file(tmp_path, monkeypatch):
    target = tmp_path / "util" / "device_state.json"
    monkeypatch.setattr(device_state, "device_state_path", lambda: target)
    return target


def _write(target, payload) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload), encoding="utf-8")


# ─── the store ───


def test_a_recorded_address_reads_back_with_format_version(state_file) -> None:
    device_state.record_last_good(DevicePin(PIN), CACHED_IP)
    data = json.loads(state_file.read_text())
    assert data["_format_version"] == "1.0"
    assert data["identities"][PIN]["address"] == CACHED_IP and data["identities"][PIN]["last_seen"]
    assert device_state.last_good_address(DevicePin(PIN)) == CACHED_IP
    assert device_state.last_good_address(DevicePin(OTHER)) is None


@pytest.mark.parametrize("address", ["robot.local", "010.0.2.63", "0xc0.0.2.63", "3221226047", "::1", ""])
def test_only_a_canonical_ipv4_literal_is_cached(state_file, address: str) -> None:
    device_state.record_last_good(DevicePin(PIN), address)
    assert not state_file.exists()


def test_an_unpinned_identity_is_never_cached(state_file) -> None:
    device_state.record_last_good(DevicePin.UNPINNED, CACHED_IP)
    assert not state_file.exists()
    assert device_state.last_good_address(DevicePin.UNPINNED) is None


def test_a_newer_file_is_never_overwritten_and_reads_as_no_cache(state_file, caplog) -> None:
    newer = {"_format_version": "2.0", "identities": {PIN: {"address": CACHED_IP}}}
    _write(state_file, newer)
    assert device_state.last_good_address(DevicePin(PIN)) is None
    device_state.record_last_good(DevicePin(PIN), "192.0.2.64")
    assert json.loads(state_file.read_text()) == newer
    assert "newer Maxim" in caplog.text


@pytest.mark.parametrize("raw", ["{not json", "[]", '{"identities": []}', '{"_format_version": 1.0, "identities": {}}'])
def test_a_malformed_file_reads_as_no_cache_and_is_replaced(state_file, raw: str) -> None:
    state_file.parent.mkdir(parents=True)
    state_file.write_text(raw)
    assert device_state.last_good_address(DevicePin(PIN)) is None
    device_state.record_last_good(DevicePin(PIN), CACHED_IP)
    assert device_state.last_good_address(DevicePin(PIN)) == CACHED_IP


def test_malformed_rows_are_dropped_not_trusted(state_file) -> None:
    _write(
        state_file,
        {
            "_format_version": "1.0",
            "identities": {
                PIN: {"address": "robot.local"},
                "NOT-HEX": {"address": CACHED_IP},
                OTHER: {"address": CACHED_IP, "last_seen": "2026-12-05T00:00:00+00:00"},
            },
        },
    )
    assert device_state.last_good_address(DevicePin(PIN)) is None
    assert device_state.last_good_address(DevicePin(OTHER)) == CACHED_IP


# ─── the controller ───


def test_a_verified_networked_connect_records_the_literal(sdk, state_file) -> None:  # noqa: F811
    assert _connect(sdk, _pinned(), _mini(_rest())) is True
    assert device_state.last_good_address(DevicePin(PIN)) == ROBOT_IP


def test_a_refused_connect_records_nothing(sdk, state_file) -> None:  # noqa: F811
    sdk.rest = [_rest(hardware_id=OTHER)]
    with pytest.raises(DeviceIdentityMismatch):
        _connect(sdk, _pinned(), _mini(_rest()))
    assert not state_file.exists()


def test_an_unreachable_host_falls_back_to_the_cached_address(sdk, state_file, monkeypatch) -> None:  # noqa: F811
    device_state.record_last_good(DevicePin(PIN), CACHED_IP)
    from maxim.hardware.reachy import probe as reachy_probe

    dialled: list[str] = []

    def tcp(address, port, timeout):
        dialled.append(address)
        return "refused" if address == ROBOT_IP else None

    monkeypatch.setattr(reachy_probe, "tcp_connect_error", tcp)
    sdk.rest = [_rest(wlan_ip=CACHED_IP)]
    assert _connect(sdk, _pinned(), _mini(_rest(wlan_ip=CACHED_IP))) is True
    assert dialled[:2] == [ROBOT_IP, CACHED_IP]
    assert sdk.mod.ReachyMini.call_args.kwargs["host"] == CACHED_IP


def test_an_identity_refusal_at_the_host_never_falls_back(sdk, state_file) -> None:  # noqa: F811
    device_state.record_last_good(DevicePin(PIN), CACHED_IP)
    sdk.rest = [_rest(hardware_id=OTHER), _rest()]
    with pytest.raises(DeviceIdentityMismatch):
        _connect(sdk, _pinned(), _mini(_rest()))
    assert sdk.rest_reads == 1  # the cached candidate was never probed


def test_when_both_candidates_fail_the_error_names_each(sdk, state_file, monkeypatch) -> None:  # noqa: F811
    device_state.record_last_good(DevicePin(PIN), CACHED_IP)
    from maxim.hardware.reachy import probe as reachy_probe

    monkeypatch.setattr(reachy_probe, "tcp_connect_error", lambda address, port, timeout: "refused")
    with pytest.raises(DeviceUnreachable) as err:
        _connect(sdk, _pinned(), _mini(_rest()))
    assert ROBOT_IP in str(err.value) and CACHED_IP in str(err.value)


def test_a_tunnel_or_localhost_link_has_no_second_candidate(sdk, state_file) -> None:  # noqa: F811
    device_state.record_last_good(DevicePin(PIN), CACHED_IP)
    ctl = _pinned(connection_mode="localhost_only", media_backend="no_media")
    assert _connect(sdk, ctl, _mini(_rest())) is True
    assert device_state.last_good_address(DevicePin(PIN)) == CACHED_IP  # a loopback link records nothing


def test_an_unreachable_tunnel_never_falls_back_to_the_lan(sdk, state_file, monkeypatch) -> None:  # noqa: F811
    """Review 1d-i E3: a failed tunnel/localhost link must not be bypassed by the cached LAN literal."""
    device_state.record_last_good(DevicePin(PIN), CACHED_IP)
    from maxim.hardware.reachy import probe as reachy_probe

    dialled: list[str] = []

    def tcp(address, port, timeout):
        dialled.append(address)
        return "refused"

    monkeypatch.setattr(reachy_probe, "tcp_connect_error", tcp)
    ctl = _pinned(connection_mode="localhost_only", media_backend="no_media")
    with pytest.raises(DeviceUnreachable):
        _connect(sdk, ctl, _mini(_rest()))
    assert CACHED_IP not in dialled


def test_a_cached_address_equal_to_the_host_is_not_probed_twice(sdk, state_file, monkeypatch) -> None:  # noqa: F811
    device_state.record_last_good(DevicePin(PIN), ROBOT_IP)
    from maxim.hardware.reachy import probe as reachy_probe

    dialled: list[str] = []

    def tcp(address, port, timeout):
        dialled.append(address)
        return "refused"

    monkeypatch.setattr(reachy_probe, "tcp_connect_error", tcp)
    with pytest.raises(DeviceUnreachable):
        _connect(sdk, _pinned(), _mini(_rest()))
    assert dialled.count(ROBOT_IP) == 1


def test_an_identity_refusal_at_the_cached_address_stays_typed(sdk, state_file, monkeypatch) -> None:  # noqa: F811
    """Review 1d-i E1: §4.5 never retries an identity failure, so it is not downgraded to DeviceUnreachable."""
    device_state.record_last_good(DevicePin(PIN), CACHED_IP)
    from maxim.hardware.reachy import probe as reachy_probe

    monkeypatch.setattr(
        reachy_probe, "tcp_connect_error", lambda address, port, timeout: "refused" if address == ROBOT_IP else None
    )
    sdk.rest = [_rest(hardware_id=OTHER, wlan_ip=CACHED_IP)]
    with pytest.raises(DeviceIdentityMismatch):
        _connect(sdk, _pinned(), _mini(_rest()))


def test_an_unreadable_state_directory_never_stops_a_lookup(state_file) -> None:
    """Review 1d-i E2: is_file() raises PermissionError on 3.12+ under an unreadable parent."""
    import os
    import sys

    if sys.platform == "win32" or os.geteuid() == 0:
        pytest.skip("POSIX permissions as a non-root user")
    device_state.record_last_good(DevicePin(PIN), CACHED_IP)
    state_file.parent.chmod(0)
    try:
        assert device_state.last_good_address(DevicePin(PIN)) is None
    finally:
        state_file.parent.chmod(0o755)


def test_a_relative_data_home_caches_nothing(monkeypatch, tmp_path) -> None:
    """Review 1d-i W5: resolved like robots.yaml, so a relative MAXIM_DATA_HOME never caches under the cwd."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MAXIM_DATA_HOME", "rel-home")
    device_state.record_last_good(DevicePin(PIN), CACHED_IP)
    assert device_state.last_good_address(DevicePin(PIN)) is None
    assert not (tmp_path / "rel-home").exists()
