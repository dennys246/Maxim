"""#1806 PR 3: ``maxim discover`` and ``maxim device add <name>`` with no host (owner D34).

Discovery output is labelled advertised and unverified; the host-less ``add`` lists only rows whose daemon reported
an id over REST, needs a terminal, and refuses a cut-short browse. ``discover`` and the REST reads are faked.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
import yaml

from maxim import cli, cli_device
from maxim.devices import _read
from maxim.hardware.reachy import identity
from maxim.hardware.reachy import probe as reachy_probe
from maxim.hardware.reachy.discovery import Advertised, DiscoveredDevice, DiscoveryReport

PIN = "0123456789abcdef"
A = "192.168.1.20"
B = "192.168.1.21"


@pytest.fixture
def home(tmp_path, monkeypatch):
    from maxim.utils.paths import _reset_caches

    monkeypatch.setenv("MAXIM_DATA_HOME", str(tmp_path))
    _reset_caches()
    (tmp_path / "robots.yaml").write_text(
        f'robots:\n  rosie:\n    type: reachy_mini\n    hardware_id: "{PIN}"\n    config: {{host: 192.168.1.9}}\n'
    )
    yield tmp_path
    _reset_caches()


@pytest.fixture
def net(monkeypatch):
    state: dict[str, Any] = {"answers": {}, "report": DiscoveryReport(), "timeouts": []}

    def probe_daemon(target, **_kw):
        return state["answers"].get(target) or reachy_probe.ProbeOutcome(target=target, failure="tcp", error="x")

    def discover(timeout=5.0):
        state["timeouts"].append(timeout)
        return state["report"]

    monkeypatch.setattr(reachy_probe, "probe_daemon", probe_daemon)
    monkeypatch.setattr(identity, "proxy_refusal", lambda _address: None)
    monkeypatch.setattr(_read, "discover", discover)
    monkeypatch.setattr("maxim.devices.discover", discover)
    monkeypatch.setattr(cli_device, "_mesh_node_names", lambda: ["leader-box"])
    return state


def _outcome(address: str, hardware_id: str | None, wlan_ip: str | None = None) -> reachy_probe.ProbeOutcome:
    return reachy_probe.ProbeOutcome(
        target=address, address=address, version="1.8.3", state="running", hardware_id=hardware_id,
        wlan_ip=wlan_ip or address, robot_name="reachy_mini", simulation_enabled=False, mockup_sim_enabled=False,
        sdk_version=(1, 8), daemon_version=(1, 8), era="match",
    )  # fmt: skip


def _device(*reachable: str, name: str = "kitchen", claimed: str | None = None) -> DiscoveredDevice:
    return DiscoveredDevice(
        instance=Advertised(name), robot_name=Advertised(name), addresses=reachable, reachable=reachable,
        claimed_id=claimed, advertised_port=8000,
    )  # fmt: skip


# ── maxim discover ──────────────────────────────────────────────────────────────────────────────────────────────


def test_discover_is_dispatched_and_labels_everything_advertised(home, net, capsys) -> None:
    net["report"] = DiscoveryReport(devices=(_device(A, claimed=PIN),), unresolved_records=2)
    assert cli._dispatch_tool_cli(["discover", "--timeout", "2"]) == 0
    out = capsys.readouterr().out
    assert "Discovered (advertised, unverified):" in out and "kitchen" in out and f"claims {PIN}" in out
    assert "dropped over cap: dropped records 0, unresolved records 2" in out
    assert "rosie" in out and "Mesh nodes: leader-box" in out
    assert net["timeouts"] == [2.0]


def test_discover_json_reveals_for_the_operator(home, net, capsys) -> None:
    net["report"] = DiscoveryReport(devices=(_device(A),))
    assert cli_device.run_discover_subcommand(["--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    (row,) = data["advertised_unverified"]
    assert row["instance"] == "kitchen" and row["reachable"] == [A] and data["truncated"] is False
    assert [e["name"] for e in data["entries"]] == ["rosie"] and data["mesh_nodes"] == ["leader-box"]


def test_discover_with_nothing_found_names_the_platform_hint(home, net, capsys, monkeypatch) -> None:
    monkeypatch.setattr(cli_device.sys, "platform", "darwin")
    assert cli_device.run_discover_subcommand([]) == 0
    assert "Local Network" in capsys.readouterr().out


@pytest.mark.parametrize("argv", [["--timeout", "nan"], ["--timeout"], ["--bogus"]])
def test_discover_usage_errors_exit_2(home, monkeypatch, argv) -> None:
    monkeypatch.setattr(cli_device, "_mesh_node_names", lambda: [])
    assert cli_device.run_discover_subcommand(argv) == 2


def test_discover_unavailable_exits_2_with_its_hint(home, monkeypatch, capsys) -> None:
    from maxim import _offline

    monkeypatch.setattr(_offline, "is_offline", lambda: True)
    assert cli_device.run_discover_subcommand([]) == 2
    err = capsys.readouterr().err
    assert "offline" in err and "fix:" in err


# ── maxim device add <name> ─────────────────────────────────────────────────────────────────────────────────────


@pytest.fixture
def tty(monkeypatch):
    answers: list[str] = []
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _prompt="": answers.pop(0))
    return answers


def test_add_without_a_host_lists_verified_rows_and_adds_the_pick(home, net, tty, capsys) -> None:
    new = "fedcba9876543210"
    net["answers"][A] = _outcome(A, new)
    net["answers"][B] = _outcome(B, None)
    net["report"] = DiscoveryReport(devices=(_device(A), _device(B, name="other")))
    tty.extend(["1", "1"])  # the pick; add reads the identity again (no prompt)
    assert cli_device.run_device_subcommand(["add", "newbie"]) == 0
    out = capsys.readouterr().out
    assert f"1. {A}  hardware_id {new}" in out and "advertised as kitchen" in out
    assert f"{B}  unreported hardware_id" in out and "\n2. " not in out
    robots = yaml.safe_load((home / "robots.yaml").read_text())["robots"]
    assert robots["newbie"]["hardware_id"] == new and robots["newbie"]["config"]["host"] == A


def test_add_without_a_host_needs_a_terminal(home, net, monkeypatch, capsys) -> None:
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    assert cli_device.run_device_subcommand(["add", "newbie"]) == 2
    assert "give the host" in capsys.readouterr().err and net["timeouts"] == []


def test_add_without_a_host_refuses_unpinned(home, net, tty) -> None:
    assert cli_device.run_device_subcommand(["add", "newbie", "--unpinned"]) == 2


def test_add_without_a_host_refuses_a_truncated_report(home, net, tty, capsys) -> None:
    net["report"] = DiscoveryReport(devices=(_device(A),), dropped_records=3)
    assert cli_device.run_device_subcommand(["add", "newbie"]) == 2
    assert "give the host" in capsys.readouterr().err


def test_add_without_a_host_refuses_too_many_answering(home, net, tty) -> None:
    net["report"] = DiscoveryReport(devices=tuple(_device(f"192.168.1.{i}") for i in range(30, 35)))
    assert cli_device.run_device_subcommand(["add", "newbie"]) == 2


def test_add_without_a_host_refuses_one_id_on_two_wlan_ips(home, net, tty, capsys) -> None:
    new = "fedcba9876543210"
    net["answers"][A] = _outcome(A, new)
    net["answers"][B] = _outcome(B, new)
    net["report"] = DiscoveryReport(devices=(_device(A), _device(B)))
    assert cli_device.run_device_subcommand(["add", "newbie"]) == 2
    assert "different wlan_ip" in capsys.readouterr().err


def test_add_without_a_host_cancel_adds_nothing(home, net, tty, capsys) -> None:
    net["answers"][A] = _outcome(A, "fedcba9876543210")
    net["report"] = DiscoveryReport(devices=(_device(A),))
    tty.append("")
    before = (home / "robots.yaml").read_text()
    assert cli_device.run_device_subcommand(["add", "newbie"]) == 0
    assert "Nothing added." in capsys.readouterr().out and (home / "robots.yaml").read_text() == before


def test_add_without_a_host_refuses_a_taken_name_before_browsing(home, net, tty) -> None:
    assert cli_device.run_device_subcommand(["add", "rosie"]) == 2
    assert net["timeouts"] == []
