"""#1806 PR 2-i: ``maxim.devices`` ``rename``, ``forget``, ``use`` (``maxim connect``), the name rules and the
mesh-name namespace. Every network seam is faked; nothing dials.
"""

from __future__ import annotations

import pytest
import yaml

from maxim import devices
from maxim.cli_device import run_connect_subcommand, run_device_subcommand
from maxim.exceptions import (
    DeviceNameClaimed,
    DeviceNameRefused,
    DeviceNotFound,
    DeviceUnpinned,
    DeviceUnreachable,
    RobotsConfigError,
)
from maxim.hardware import device_state
from maxim.hardware.devices_types import DevicePin
from maxim.hardware.reachy import identity
from maxim.hardware.reachy import probe as reachy_probe

PIN = "0123456789abcdef"
HOST = "192.0.2.10"

REGISTRY = f"""robots:
  rosie:
    type: reachy_mini
    primary: true
    hardware_id: "{PIN}"
    config: {{host: {HOST}}}
  carl:
    type: reachy_mini
    config: {{host: 192.0.2.11, robot_name: carl}}
  sim:
    type: simulated
"""

MESH = """cluster_key: sk-test
self: leader-desk
protocol_version: 1
nodes:
  - name: leader-desk
    url: http://192.0.2.50:8099/v1
    role: leader
  - name: Studio
    url: http://192.0.2.51:8099/v1
    role: peer
"""


@pytest.fixture
def data_home(tmp_path, monkeypatch):
    from maxim.utils.paths import _reset_caches

    monkeypatch.setenv("MAXIM_DATA_HOME", str(tmp_path))
    _reset_caches()
    (tmp_path / "robots.yaml").write_text(REGISTRY)
    yield tmp_path
    _reset_caches()


@pytest.fixture
def mesh(tmp_path, monkeypatch):
    import maxim.peer.mesh_config as mesh_config

    path = tmp_path / "mesh.yml"
    path.write_text(MESH)
    monkeypatch.setattr(mesh_config, "mesh_config_path", lambda: path)
    return path


@pytest.fixture
def probes(monkeypatch):
    calls: list[str] = []
    answers: dict[str, reachy_probe.ProbeOutcome] = {}

    def fake(target, **_kw):
        calls.append(target)
        return answers.get(target) or reachy_probe.ProbeOutcome(target=target, failure="resolve", error="unit")

    monkeypatch.setattr(reachy_probe, "probe_daemon", fake)
    monkeypatch.setattr(identity, "proxy_refusal", lambda _address: None)
    return calls, answers


def _outcome(address: str, **over) -> reachy_probe.ProbeOutcome:
    fields = {
        "target": address,
        "address": address,
        "version": "1.8.3",
        "state": "running",
        "hardware_id": PIN,
        "wlan_ip": address,
        "simulation_enabled": False,
        "mockup_sim_enabled": False,
        "sdk_version": (1, 8),
        "daemon_version": (1, 8),
        "era": "match",
    }
    fields.update(over)
    return reachy_probe.ProbeOutcome(**fields)


def _robots(home) -> dict:
    return yaml.safe_load((home / "robots.yaml").read_text())["robots"]


# ── names ────────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("bad", ["", "Rosie", "-x", "_x", "a b", "a.b", "x" * 64, "ré", 5, None])
def test_invalid_names_are_refused(bad) -> None:
    with pytest.raises(DeviceNameRefused):
        devices.validate_name(bad)


@pytest.mark.parametrize("good", ["rosie", "r2", "0", "a-b_c", "x" * 63])
def test_valid_names_pass(good) -> None:
    assert devices.validate_name(good) == good


def test_a_mesh_node_name_is_refused_casefolded(mesh) -> None:
    with pytest.raises(DeviceNameRefused, match="mesh node 'Studio'"):
        devices.validate_name("studio")


def test_a_malformed_mesh_file_only_warns(mesh, caplog) -> None:
    mesh.write_text("nodes:\n  - url: no-name\n")
    with caplog.at_level("WARNING"):
        assert devices.validate_name("studio") == "studio"
    assert "mesh.yml could not be read" in caplog.text


def test_an_explicit_selection_of_a_mesh_name_is_refused_at_read_time(data_home, mesh, probes) -> None:
    """§1: checked at read time too, in select_robot's explicit branch (--device, $MAXIM_DEVICE, every verb)."""
    from maxim.hardware.config import RobotRequest, load_robots_config, select_robot

    (data_home / "robots.yaml").write_text(REGISTRY.replace("  carl:", "  studio:"))
    with pytest.raises(DeviceNameClaimed):
        select_robot(load_robots_config(), RobotRequest(device="studio", unpinned=True))
    with pytest.raises(DeviceNameClaimed):
        devices.resolve("studio", unpinned=True)
    assert devices.get("studio").name == "studio"  # reading the entry is fine; using it is not


# ── rename ───────────────────────────────────────────────────────────────────────────────────────


def test_rename_keeps_position_primary_and_contents(data_home) -> None:
    entry = devices.rename("rosie", "rosa")
    assert entry.name == "rosa" and entry.primary and entry.pin == DevicePin(PIN)
    robots = _robots(data_home)
    assert list(robots) == ["rosa", "carl", "sim"]
    assert robots["rosa"]["config"] == {"host": HOST}


def test_rename_refusals_write_nothing(data_home, mesh) -> None:
    before = (data_home / "robots.yaml").read_text()
    with pytest.raises(DeviceNameRefused, match="already has an entry"):
        devices.rename("rosie", "carl")
    with pytest.raises(DeviceNameRefused):
        devices.rename("rosie", "Rosa")
    with pytest.raises(DeviceNameRefused, match="mesh node"):
        devices.rename("rosie", "leader-desk")
    with pytest.raises(DeviceNotFound):
        devices.rename("nobody", "x")
    assert (data_home / "robots.yaml").read_text() == before


# ── forget ───────────────────────────────────────────────────────────────────────────────────────


def test_forget_the_primary_clears_the_marker_and_the_cached_address(data_home, caplog) -> None:
    device_state.record_last_good(DevicePin(PIN), "192.0.2.77")
    with caplog.at_level("WARNING"):
        removed = devices.forget("rosie")
    assert removed.name == "rosie" and removed.primary
    assert "no entry is marked primary now" in caplog.text
    robots = _robots(data_home)
    assert list(robots) == ["carl", "sim"] and not any(e.get("primary") for e in robots.values())
    assert device_state.last_good_address(DevicePin(PIN)) is None


def test_forget_keeps_the_cache_row_another_entry_still_pins(data_home) -> None:
    (data_home / "robots.yaml").write_text(
        REGISTRY + f'  twin:\n    type: reachy_mini\n    hardware_id: "{PIN}"\n    config: {{host: 192.0.2.12}}\n'
    )
    device_state.record_last_good(DevicePin(PIN), "192.0.2.77")
    devices.forget("rosie")
    assert device_state.last_good_address(DevicePin(PIN)) == "192.0.2.77"


def test_forget_unknown(data_home) -> None:
    with pytest.raises(DeviceNotFound):
        devices.forget("nobody")


def test_forget_refuses_an_entry_changed_underneath(data_home, monkeypatch) -> None:
    import maxim.devices._read as read

    real_get = read.get

    def stale_get(name):
        entry = real_get(name)
        (data_home / "robots.yaml").write_text(REGISTRY.replace(PIN, "fedcba9876543210"))
        return entry

    monkeypatch.setattr(read, "get", stale_get)
    with pytest.raises(RobotsConfigError, match="changed while"):
        devices.forget("rosie")


# ── use / maxim connect ──────────────────────────────────────────────────────────────────────────


def test_use_moves_primary_after_a_rest_verification_and_writes_no_cache(data_home, probes) -> None:
    calls, answers = probes
    answers["192.0.2.11"] = _outcome("192.0.2.11", hardware_id=None)
    found = devices.use("carl", unpinned=True)
    assert found.via == "unpinned"
    robots = _robots(data_home)
    assert robots["carl"]["primary"] is True and "primary" not in robots["rosie"]
    assert calls == ["192.0.2.11"]
    assert not device_state.device_state_path().exists()  # owner D25: REST only, no cache write


def test_use_a_pinned_entry(data_home, probes) -> None:
    _, answers = probes
    answers[HOST] = _outcome(HOST)
    found = devices.use("rosie")
    assert found.verified and _robots(data_home)["rosie"]["primary"] is True


def test_use_refusals_leave_primary_alone(data_home, probes) -> None:
    before = (data_home / "robots.yaml").read_text()
    with pytest.raises(DeviceUnpinned):
        devices.use("carl")
    with pytest.raises(DeviceUnreachable):
        devices.use("rosie")
    with pytest.raises(DeviceNotFound):
        devices.use("nobody")
    assert (data_home / "robots.yaml").read_text() == before


def test_use_refuses_an_entry_changed_between_check_and_write(data_home, probes, monkeypatch) -> None:
    import maxim.devices._read as read

    _, answers = probes
    answers[HOST] = _outcome(HOST)
    real_resolve = read.resolve

    def racing_resolve(name, **kw):
        found = real_resolve(name, **kw)
        (data_home / "robots.yaml").write_text(REGISTRY.replace(PIN, "fedcba9876543210"))
        return found

    monkeypatch.setattr(read, "resolve", racing_resolve)
    with pytest.raises(RobotsConfigError, match="changed while connecting"):
        devices.use("rosie")


# ── CLI ──────────────────────────────────────────────────────────────────────────────────────────


def test_cli_rename_and_forget(data_home, capsys) -> None:
    assert run_device_subcommand(["rename", "rosie", "rosa"]) == 0
    assert "Renamed rosie to rosa (still the primary robot)." in capsys.readouterr().out
    assert run_device_subcommand(["forget", "rosa"]) == 0
    out = capsys.readouterr().out
    assert "Removed rosa." in out and "no entry is marked primary now" in out


@pytest.mark.parametrize(
    "argv",
    [["rename", "rosie"], ["rename", "rosie", "Bad"], ["forget"], ["forget", "nobody"], ["rename", "a", "b", "--json"]],
)
def test_cli_write_refusals_exit_2(data_home, argv, capsys) -> None:
    assert run_device_subcommand(argv) == 2


def test_cli_connect(data_home, probes, capsys) -> None:
    _, answers = probes
    answers[HOST] = _outcome(HOST)
    assert run_connect_subcommand(["rosie"]) == 0
    assert f"rosie is now the primary robot (verified hardware_id {PIN} at {HOST}" in capsys.readouterr().out
    answers["192.0.2.11"] = _outcome("192.0.2.11", hardware_id=None)
    assert run_connect_subcommand(["carl"]) == 2
    assert run_connect_subcommand(["carl", "--unpinned"]) == 0
    assert "UNPINNED" in capsys.readouterr().out
    assert run_connect_subcommand([]) == 2
    assert run_connect_subcommand(["a", "b"]) == 2
    assert run_connect_subcommand(["--help"]) == 0


def test_main_dispatches_connect(data_home, probes, capsys) -> None:
    from maxim.cli import _dispatch_tool_cli

    _, answers = probes
    answers[HOST] = _outcome(HOST)
    assert _dispatch_tool_cli(["connect", "rosie"]) == 0
    assert "rosie is now the primary robot" in capsys.readouterr().out
    assert run_connect_subcommand(["--help"]) == 0
    assert "Not `maxim peer connect`" in capsys.readouterr().out


# ── review 2-i (Executor) ────────────────────────────────────────────────────────────────────────


def test_a_non_utf8_mesh_file_only_warns(mesh, caplog) -> None:
    mesh.write_bytes(b"nodes:\n  - name: \xff\n")
    with caplog.at_level("WARNING"):
        assert devices.validate_name("studio") == "studio"
    assert "mesh.yml could not be read" in caplog.text


def test_rename_collision_is_casefolded(data_home) -> None:
    (data_home / "robots.yaml").write_text(REGISTRY.replace("  carl:", "  Carl:"))
    with pytest.raises(DeviceNameRefused, match="'Carl'"):
        devices.rename("rosie", "carl")


def test_use_refuses_an_unpinned_entry_whose_address_changed_mid_verb(data_home, probes, monkeypatch) -> None:
    import maxim.devices._read as read

    _, answers = probes
    answers["192.0.2.11"] = _outcome("192.0.2.11", hardware_id=None)
    real_resolve = read.resolve

    def racing_resolve(name, **kw):
        found = real_resolve(name, **kw)
        (data_home / "robots.yaml").write_text(REGISTRY.replace("192.0.2.11", "192.0.2.99"))
        return found

    monkeypatch.setattr(read, "resolve", racing_resolve)
    with pytest.raises(RobotsConfigError, match="changed while connecting"):
        devices.use("carl", unpinned=True)


def test_forget_identity_leaves_an_unusable_file_alone(data_home) -> None:
    target = device_state.device_state_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text('{"_format_version": "9.0", "identities": {}}')
    device_state.forget_identity(DevicePin(PIN))
    assert target.read_text() == '{"_format_version": "9.0", "identities": {}}'


def test_cli_json_is_refused_on_write_verbs_before_any_write(data_home, capsys) -> None:
    before = (data_home / "robots.yaml").read_text()
    assert run_device_subcommand(["rename", "rosie", "rosa", "--json"]) == 2
    assert run_device_subcommand(["forget", "rosie", "--json"]) == 2
    assert (data_home / "robots.yaml").read_text() == before


def test_cli_connect_refuses_an_option_as_a_name(data_home, capsys) -> None:
    assert run_connect_subcommand(["-x"]) == 2
    assert "give one entry name" in capsys.readouterr().err


def test_connect_is_a_non_sim_subcommand() -> None:
    from maxim.cli import _NON_SIM_SUBCOMMANDS

    assert {"device", "connect"} <= _NON_SIM_SUBCOMMANDS


# ── review 2-i (Wire) ────────────────────────────────────────────────────────────────────────────


def test_connect_says_when_a_bare_run_would_pick_another_entry(data_home, probes, monkeypatch, capsys) -> None:
    """W1: an entry keyed reachy_mini (or $MAXIM_ROBOT_NAME) wins over primary: for a run with no robot named."""
    _, answers = probes
    monkeypatch.delenv("MAXIM_ROBOT_NAME", raising=False)
    (data_home / "robots.yaml").write_text(
        "robots:\n  reachy_mini:\n    type: reachy_mini\n    config: {host: 192.0.2.20}\n"
        "  carl:\n    type: reachy_mini\n    config: {host: 192.0.2.11, robot_name: carl}\n"
    )
    answers["192.0.2.11"] = _outcome("192.0.2.11", hardware_id=None)
    assert run_connect_subcommand(["carl", "--unpinned"]) == 0
    out = capsys.readouterr().out
    assert "carl is now the primary robot" in out and "still picks 'reachy_mini'" in out
    assert "Use --device carl --unpinned" in out
    assert devices.bare_run_entry() == ("reachy_mini", None)


def test_connect_is_quiet_when_the_bare_run_agrees(data_home, probes, monkeypatch, capsys) -> None:
    _, answers = probes
    monkeypatch.delenv("MAXIM_ROBOT_NAME", raising=False)
    answers[HOST] = _outcome(HOST)
    assert run_connect_subcommand(["rosie"]) == 0
    assert "still picks" not in capsys.readouterr().out


def test_an_unknown_name_is_not_found_even_when_a_node_claims_it(data_home, mesh) -> None:
    with pytest.raises(DeviceNotFound):
        devices.resolve("studio", unpinned=True)


def test_connect_says_when_a_bare_run_would_be_refused(data_home, probes, monkeypatch, capsys) -> None:
    """D4: a pinned registry refuses a bare run that lands on an unpinned primary; the note says refused."""
    _, answers = probes
    monkeypatch.delenv("MAXIM_ROBOT_NAME", raising=False)
    answers["192.0.2.11"] = _outcome("192.0.2.11", hardware_id=None)
    assert run_connect_subcommand(["carl", "--unpinned"]) == 0
    out = capsys.readouterr().out
    assert "would be refused" in out and "--device carl" in out
    picks, refused = devices.bare_run_entry()
    assert picks is None and refused
