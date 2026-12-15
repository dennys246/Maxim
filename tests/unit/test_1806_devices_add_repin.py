"""#1806 PR 2-ii: ``maxim.devices.add`` / ``repin`` and ``maxim device add | repin``.

The identity is read over REST at the address being written, through a pinned connect's refusals, and an id another
entry pins is refused. Every network seam is faked; nothing dials.
"""

from __future__ import annotations

import pytest
import yaml

from maxim import devices
from maxim.cli_device import run_device_subcommand
from maxim.exceptions import (
    DeviceAddressless,
    DeviceConfigRefused,
    DeviceIdentityMismatch,
    DeviceIdentityUnreported,
    DeviceLocalRefused,
    DeviceNameRefused,
    DeviceNotFound,
    DevicePinTaken,
    DeviceRepinDeclined,
    DeviceUnreachable,
    RobotsConfigError,
)
from maxim.hardware import device_state
from maxim.hardware.devices_types import DevicePin, RepinContext
from maxim.hardware.reachy import identity
from maxim.hardware.reachy import probe as reachy_probe

PIN = "0123456789abcdef"
NEW = "fedcba9876543210"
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
  bare:
    type: reachy_mini
  tun:
    type: reachy_mini
    config: {{host: 192.0.2.12, tunnel: true}}
  onboard:
    type: reachy_mini
    config: {{connection_mode: localhost_only}}
  sim:
    type: simulated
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
def probes(monkeypatch):
    calls: list[tuple[str, bool]] = []
    answers: dict[str, reachy_probe.ProbeOutcome] = {}

    def fake(target, *, explicit_host=False, **_kw):
        calls.append((target, explicit_host))
        return answers.get(target) or reachy_probe.ProbeOutcome(target=target, failure="resolve", error="unit")

    monkeypatch.setattr(reachy_probe, "probe_daemon", fake)
    monkeypatch.setattr(identity, "proxy_refusal", lambda _address: None)
    return calls, answers


def _outcome(target: str, address: str | None = None, **over) -> reachy_probe.ProbeOutcome:
    address = address or target
    fields = {
        "target": target,
        "address": address,
        "version": "1.8.3",
        "state": "running",
        "hardware_id": NEW,
        "wlan_ip": address,
        "robot_name": "reachy_mini",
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


def _yes(_context: RepinContext) -> bool:
    return True


def _never(_context: RepinContext) -> bool:
    raise AssertionError("confirm must not be asked")


# ── add ──────────────────────────────────────────────────────────────────────────────────────────


def test_add_pins_the_reported_id_at_the_verified_literal(data_home, probes) -> None:
    calls, answers = probes
    answers["reachy.local"] = _outcome("reachy.local", "192.0.2.20")
    entry = devices.add("newbie", "reachy.local")
    assert calls == [("reachy.local", True)]  # the typed host is the one literal dialled, as an explicit host
    raw = _robots(data_home)["newbie"]
    assert raw == {
        "type": "reachy_mini",
        "hardware_id": NEW,
        "config": {"host": "192.0.2.20", "robot_name": "reachy_mini"},
    }
    assert entry.pin == DevicePin(NEW) and entry.host == "192.0.2.20" and not entry.primary
    assert list(_robots(data_home))[-1] == "newbie"  # appended; the others are untouched
    assert _robots(data_home)["rosie"]["primary"] is True
    assert not (data_home / "util" / "device_state.json").exists()  # no address cached (only a session records)


def test_add_quotes_the_pin_so_it_reloads_as_a_string(data_home, probes) -> None:
    _, answers = probes
    answers["192.0.2.21"] = _outcome("192.0.2.21", hardware_id="0000000000000001")
    devices.add("digits", "192.0.2.21")
    assert devices.get("digits").pin.hardware_id == "0000000000000001"


@pytest.mark.parametrize("name", ["rosie", "Rosie", "ROSIE", "bad name", "x" * 64])
def test_add_refuses_a_taken_or_invalid_name_before_any_probe(data_home, probes, name) -> None:
    calls, _ = probes
    before = (data_home / "robots.yaml").read_text()
    with pytest.raises(DeviceNameRefused):
        devices.add(name, "192.0.2.20")
    assert calls == []  # the name rules run before anything is dialled
    assert (data_home / "robots.yaml").read_text() == before


def test_add_refuses_an_id_another_entry_pins(data_home, probes) -> None:
    _, answers = probes
    answers["192.0.2.20"] = _outcome("192.0.2.20", hardware_id=PIN)
    before = (data_home / "robots.yaml").read_text()
    with pytest.raises(DevicePinTaken, match="rosie"):
        devices.add("twin", "192.0.2.20")
    assert (data_home / "robots.yaml").read_text() == before


def test_add_an_unreported_id_needs_unpinned(data_home, probes) -> None:
    _, answers = probes
    answers["192.0.2.20"] = _outcome("192.0.2.20", hardware_id=None)
    with pytest.raises(DeviceIdentityUnreported):
        devices.add("lite", "192.0.2.20")
    assert "lite" not in _robots(data_home)
    entry = devices.add("lite", "192.0.2.20", unpinned=True)
    assert _robots(data_home)["lite"]["hardware_id"] == "unpinned"
    assert not entry.pin.is_pinned


@pytest.mark.parametrize("address", ["127.0.0.1", "169.254.1.1"])
def test_add_unpinned_still_applies_the_dial_hygiene(data_home, probes, address) -> None:
    """Review delta SF3: the null-id path has no pin for pinned_refusal, so it checks the address itself."""
    _, answers = probes
    answers["robot.lan"] = _outcome("robot.lan", address, hardware_id=None)
    before = (data_home / "robots.yaml").read_text()
    with pytest.raises(DeviceConfigRefused):
        devices.add("lite", "robot.lan", unpinned=True)
    assert (data_home / "robots.yaml").read_text() == before


def test_add_unpinned_still_pins_a_reported_id(data_home, probes) -> None:
    _, answers = probes
    answers["192.0.2.20"] = _outcome("192.0.2.20")
    assert devices.add("strict", "192.0.2.20", unpinned=True).pin == DevicePin(NEW)


@pytest.mark.parametrize(
    ("over", "error"),
    [
        ({"simulation_enabled": True}, DeviceIdentityMismatch),
        ({"mockup_sim_enabled": None}, DeviceIdentityMismatch),
        ({"hardware_id": "NOT-HEX"}, DeviceIdentityMismatch),
        ({"failure": "tcp", "error": "refused", "version": None, "state": None}, DeviceUnreachable),
        ({"state": "starting"}, DeviceUnreachable),
        ({"era": "minor_drift", "daemon_version": (1, 9), "version": "1.9.0"}, DeviceConfigRefused),
        ({"address": "127.0.0.1"}, DeviceConfigRefused),
        ({"address": "169.254.1.1"}, DeviceConfigRefused),
    ],
)
def test_add_writes_nothing_a_pinned_connect_would_refuse(data_home, probes, over, error) -> None:
    _, answers = probes
    answers["robot.lan"] = _outcome("robot.lan", over.pop("address", "192.0.2.20"), **over)
    before = (data_home / "robots.yaml").read_text()
    with pytest.raises(error):
        devices.add("newbie", "robot.lan", unpinned=True)  # unpinned grants only a null id, never these
    assert (data_home / "robots.yaml").read_text() == before


def test_add_refuses_the_proxy_the_connect_would_refuse(data_home, probes, monkeypatch) -> None:
    _, answers = probes
    answers["192.0.2.20"] = _outcome("192.0.2.20")
    monkeypatch.setattr(identity, "proxy_refusal", lambda address: DeviceLocalRefused(f"proxied {address}"))
    with pytest.raises(DeviceConfigRefused, match="proxied 192.0.2.20"):
        devices.add("newbie", "192.0.2.20")
    assert "newbie" not in _robots(data_home)


def test_add_is_refused_offline_before_any_probe(data_home, probes, monkeypatch) -> None:
    from maxim import _offline

    calls, _ = probes
    monkeypatch.setattr(_offline, "is_offline", lambda: True)
    with pytest.raises(DeviceUnreachable, match="offline"):
        devices.add("newbie", "192.0.2.20")
    assert calls == []


def test_add_rechecks_the_pin_under_the_lock(data_home, probes, monkeypatch) -> None:
    """An entry pinning the same id written between the probe and the write is still refused."""
    _, answers = probes
    answers["192.0.2.20"] = _outcome("192.0.2.20")
    real = identity.read_identity

    def racing(*a, **kw):
        out = real(*a, **kw)
        text = (data_home / "robots.yaml").read_text()
        (data_home / "robots.yaml").write_text(text + f'  racer:\n    type: reachy_mini\n    hardware_id: "{NEW}"\n')
        return out

    monkeypatch.setattr(identity, "read_identity", racing)
    with pytest.raises(DevicePinTaken, match="racer"):
        devices.add("newbie", "192.0.2.20")
    assert "newbie" not in _robots(data_home)


# ── repin ────────────────────────────────────────────────────────────────────────────────────────


def test_repin_pins_an_unpinned_entry_at_its_own_address(data_home, probes) -> None:
    calls, answers = probes
    answers["192.0.2.11"] = _outcome("192.0.2.11")
    seen: list[RepinContext] = []

    def confirm(context: RepinContext) -> bool:
        seen.append(context)
        return True

    entry = devices.repin("carl", confirm=confirm)
    assert calls == [("192.0.2.11", True)]
    (context,) = seen
    assert context.name == "carl" and not context.old.is_pinned and context.new == NEW
    assert context.host is None and context.last_seen is None and context.address == "192.0.2.11"
    assert entry.pin == DevicePin(NEW)
    assert _robots(data_home)["carl"]["config"] == {"host": "192.0.2.11", "robot_name": "carl"}


def test_repin_with_a_host_rewrites_it_and_drops_the_replaced_identitys_cache(data_home, probes) -> None:
    _, answers = probes
    device_state.record_last_good(DevicePin(PIN), "192.0.2.99")
    answers["reachy-new.lan"] = _outcome("reachy-new.lan", "192.0.2.30")
    seen: list[RepinContext] = []
    entry = devices.repin("rosie", "reachy-new.lan", confirm=lambda c: seen.append(c) or True)
    assert seen[0].old == DevicePin(PIN) and seen[0].host == "192.0.2.30" and seen[0].last_seen
    raw = _robots(data_home)["rosie"]
    assert raw["hardware_id"] == NEW and raw["config"]["host"] == "192.0.2.30" and raw["primary"] is True
    assert entry.host == "192.0.2.30"
    assert device_state.last_good_address(DevicePin(PIN)) is None  # the replaced identity's row is gone
    assert device_state.last_good_address(DevicePin(NEW)) is None  # and the new one is not recorded


def test_repin_keeps_the_cache_row_another_entry_still_pins(data_home, probes) -> None:
    _, answers = probes
    text = (data_home / "robots.yaml").read_text()
    (data_home / "robots.yaml").write_text(text + f'  rosie2:\n    type: reachy_mini\n    hardware_id: "{PIN}"\n')
    device_state.record_last_good(DevicePin(PIN), "192.0.2.99")
    answers[HOST] = _outcome(HOST)
    devices.repin("rosie", confirm=_yes)
    assert device_state.last_good_address(DevicePin(PIN)) == "192.0.2.99"


def test_a_declined_repin_writes_nothing(data_home, probes) -> None:
    _, answers = probes
    answers[HOST] = _outcome(HOST)
    before = (data_home / "robots.yaml").read_text()
    with pytest.raises(DeviceRepinDeclined):
        devices.repin("rosie", confirm=lambda _c: False)
    with pytest.raises(DeviceRepinDeclined):
        devices.repin("rosie", confirm=lambda _c: "yes")  # only True confirms
    assert (data_home / "robots.yaml").read_text() == before


def test_repin_refuses_an_unexpected_id_without_asking(data_home, probes) -> None:
    _, answers = probes
    answers[HOST] = _outcome(HOST)
    with pytest.raises(DeviceIdentityMismatch, match="expected") as raised:
        devices.repin("rosie", confirm=_never, expected_new="1111111111111111")
    assert raised.value.fix_hint.startswith("Check your network or DHCP first")
    assert devices.repin("rosie", confirm=_yes, expected_new=NEW).pin == DevicePin(NEW)


def test_expected_new_is_checked_even_when_the_id_is_unchanged(data_home, probes) -> None:
    """Review A-F4: the same-id no-op used to return before expected_new was checked."""
    _, answers = probes
    answers[HOST] = _outcome(HOST, hardware_id=PIN)
    with pytest.raises(DeviceIdentityMismatch):
        devices.repin("rosie", confirm=_never, expected_new=NEW)


def test_repin_of_a_robot_name_only_entry_needs_a_host(data_home, probes) -> None:
    """Reviews A-F1/W-F2: an entry known only by config.robot_name was read at <name>.local and pinned with no
    host:, so its next pinned connect refused it. Now repin reads where a pinned entry is looked for."""
    calls, answers = probes
    text = (data_home / "robots.yaml").read_text()
    (data_home / "robots.yaml").write_text(text + "  named:\n    type: reachy_mini\n    config: {robot_name: named}\n")
    with pytest.raises(DeviceAddressless, match="repin named <host>"):
        devices.repin("named", confirm=_never)
    assert calls == []
    answers["192.0.2.40"] = _outcome("192.0.2.40")
    entry = devices.repin("named", "192.0.2.40", confirm=_yes)
    assert entry.pin == DevicePin(NEW) and entry.host == "192.0.2.40"
    assert devices.resolve("named").verified  # the saved entry passes the pinned connect's own check


def test_repin_a_localhost_only_entry_applies_the_onboard_media_rule(data_home, probes, monkeypatch) -> None:
    """Review A-F2: LOCAL media on an unproven localhost_only entry is refused at connect, so repin must not save it."""
    _, answers = probes
    text = (data_home / "robots.yaml").read_text()
    (data_home / "robots.yaml").write_text(
        text + "  cam:\n    type: reachy_mini\n    config: {connection_mode: localhost_only, media_backend: local}\n"
    )
    answers["127.0.0.1"] = _outcome("127.0.0.1")
    monkeypatch.setattr(identity, "onboard_proven", lambda _pin: False)
    with pytest.raises(DeviceConfigRefused, match="THIS host's camera"):
        devices.repin("cam", confirm=_never)
    assert "hardware_id" not in _robots(data_home)["cam"]


def test_add_and_repin_end_on_the_connects_own_refusal(data_home, probes, monkeypatch) -> None:
    """Parity (reviews A-F3/W-F9): a refusal pinned_refusal gains later reaches add and repin with no edit here."""
    _, answers = probes
    answers["192.0.2.20"] = _outcome("192.0.2.20")
    answers[HOST] = _outcome(HOST)
    monkeypatch.setattr(identity, "pinned_refusal", lambda *a, **kw: DeviceConfigRefused("a future refusal"))
    with pytest.raises(DeviceConfigRefused, match="a future refusal"):
        devices.add("newbie", "192.0.2.20")
    with pytest.raises(DeviceConfigRefused, match="a future refusal"):
        devices.repin("rosie", confirm=_never)


def test_add_refusals_carry_hints_for_a_command_that_reads_an_id(data_home, probes) -> None:
    _, answers = probes
    answers["192.0.2.20"] = _outcome("192.0.2.20", hardware_id=None)
    answers["192.0.2.21"] = _outcome("192.0.2.21", simulation_enabled=True)
    with pytest.raises(DeviceIdentityUnreported) as unreported:
        devices.add("lite", "192.0.2.20")
    assert "--unpinned" in unreported.value.fix_hint
    with pytest.raises(DeviceIdentityMismatch) as simulated:
        devices.add("sim2", "192.0.2.21")
    assert "simulator" in simulated.value.fix_hint and "audio board" not in simulated.value.fix_hint
    assert "audio board" in DeviceIdentityMismatch.fix_hint  # the class hint, for a connect, is unchanged


def test_last_seen_shows_only_a_real_timestamp(data_home) -> None:
    import json

    device_state.record_last_good(DevicePin(PIN), "192.0.2.99")
    assert device_state.last_seen(DevicePin(PIN))
    path = device_state.device_state_path()
    data = json.loads(path.read_text())
    data["identities"][PIN]["last_seen"] = "\x1b]8;;evil\x07click"
    path.write_text(json.dumps(data))
    assert device_state.last_seen(DevicePin(PIN)) is None
    assert device_state.last_seen(DevicePin(NEW)) is None


def test_cli_add_says_when_a_bare_run_changes(data_home, probes, capsys) -> None:
    """Review W-F1: one pinned entry with no primary is what a bare run uses; a second entry changes that."""
    _, answers = probes
    (data_home / "robots.yaml").write_text(
        f'robots:\n  rosie:\n    type: reachy_mini\n    hardware_id: "{PIN}"\n    config: {{host: {HOST}}}\n'
    )
    answers["192.0.2.20"] = _outcome("192.0.2.20")
    assert run_device_subcommand(["add", "carl", "192.0.2.20"]) == 0
    out = capsys.readouterr().out
    assert "Note: a run with no robot named used rosie" in out


def test_doctor_names_the_entry_in_its_repin_hint(data_home) -> None:
    """Review delta SF1: the fix text takes the entry name, not doctor's ``robot:<id>`` row label."""
    from maxim.doctor.checks import _no_address_row

    for pinned in (True, False):
        row = _no_address_row("robot:rosie", entry="rosie", pinned=pinned)
        assert "`maxim device repin rosie <robot-ip>`" in row.fix and "robot:rosie <" not in row.fix


def test_repin_to_the_same_id_changes_nothing(data_home, probes) -> None:
    _, answers = probes
    answers[HOST] = _outcome(HOST, hardware_id=PIN)
    before = (data_home / "robots.yaml").read_text()
    assert devices.repin("rosie", confirm=_never).pin == DevicePin(PIN)
    assert (data_home / "robots.yaml").read_text() == before


def test_repin_refuses_an_id_another_entry_pins_before_asking(data_home, probes) -> None:
    _, answers = probes
    answers["192.0.2.11"] = _outcome("192.0.2.11", hardware_id=PIN)
    with pytest.raises(DevicePinTaken, match="rosie"):
        devices.repin("carl", confirm=_never)
    assert "hardware_id" not in _robots(data_home)["carl"]


def test_repin_refuses_a_null_id(data_home, probes) -> None:
    _, answers = probes
    answers[HOST] = _outcome(HOST, hardware_id=None)
    with pytest.raises(DeviceIdentityUnreported):
        devices.repin("rosie", confirm=_never)


def test_repin_never_reads_the_new_identity_at_the_cached_address(data_home, probes) -> None:
    calls, answers = probes
    device_state.record_last_good(DevicePin(PIN), "192.0.2.99")
    answers["192.0.2.99"] = _outcome("192.0.2.99")
    with pytest.raises(DeviceUnreachable):
        devices.repin("rosie", confirm=_never)
    assert [c[0] for c in calls] == [HOST]


@pytest.mark.parametrize(
    ("name", "host", "error"),
    [
        ("tun", None, DeviceConfigRefused),
        ("sim", None, DeviceConfigRefused),
        ("onboard", "192.0.2.20", DeviceConfigRefused),
        ("bare", None, DeviceAddressless),
        ("nobody", None, DeviceNotFound),
    ],
)
def test_repin_refusals_before_any_probe(data_home, probes, name, host, error) -> None:
    calls, _ = probes
    with pytest.raises(error):
        devices.repin(name, host, confirm=_never)
    assert calls == []


def test_repin_a_localhost_only_entry_reads_loopback(data_home, probes) -> None:
    calls, answers = probes
    answers["127.0.0.1"] = _outcome("127.0.0.1")
    devices.repin("onboard", confirm=_yes)
    assert calls == [("127.0.0.1", False)]
    assert _robots(data_home)["onboard"]["hardware_id"] == NEW


def test_repin_refuses_an_entry_changed_while_it_asked(data_home, probes) -> None:
    _, answers = probes
    answers[HOST] = _outcome(HOST)

    def edit_meanwhile(_context: RepinContext) -> bool:
        text = (data_home / "robots.yaml").read_text().replace(f"host: {HOST}", "host: 192.0.2.77")
        (data_home / "robots.yaml").write_text(text)
        return True

    with pytest.raises(RobotsConfigError, match="changed while"):
        devices.repin("rosie", confirm=edit_meanwhile)
    assert _robots(data_home)["rosie"]["hardware_id"] == PIN


def test_repin_rechecks_the_pin_under_the_lock(data_home, probes) -> None:
    """Review E-2: an entry pinning the new id written while repin asked is still refused."""
    _, answers = probes
    answers[HOST] = _outcome(HOST)

    def add_meanwhile(_context: RepinContext) -> bool:
        text = (data_home / "robots.yaml").read_text()
        (data_home / "robots.yaml").write_text(text + f'  racer:\n    type: reachy_mini\n    hardware_id: "{NEW}"\n')
        return True

    with pytest.raises(DevicePinTaken, match="racer"):
        devices.repin("rosie", confirm=add_meanwhile)
    assert _robots(data_home)["rosie"]["hardware_id"] == PIN


def test_repin_to_the_same_id_at_a_new_host_moves_it(data_home, probes) -> None:
    """Review E-3: the entry's own pin never counts as 'another entry pins it'."""
    _, answers = probes
    answers["192.0.2.31"] = _outcome("192.0.2.31", hardware_id=PIN)
    entry = devices.repin("rosie", "192.0.2.31", confirm=_yes)
    assert entry.pin == DevicePin(PIN) and entry.host == "192.0.2.31"


def test_repin_to_the_same_id_at_the_same_host_changes_nothing(data_home, probes) -> None:
    _, answers = probes
    answers[HOST] = _outcome(HOST, hardware_id=PIN)
    before = (data_home / "robots.yaml").read_text()
    assert devices.repin("rosie", HOST, confirm=_never).host == HOST
    assert (data_home / "robots.yaml").read_text() == before


def test_repin_is_refused_offline_before_any_probe(data_home, probes, monkeypatch) -> None:
    from maxim import _offline

    calls, _ = probes
    monkeypatch.setattr(_offline, "is_offline", lambda: True)
    with pytest.raises(DeviceUnreachable, match="offline"):
        devices.repin("rosie", confirm=_never)
    assert calls == []


def test_add_rechecks_the_name_under_the_lock(data_home, probes, monkeypatch) -> None:
    """Review E-6: an entry of the same name written while add dialled is never overwritten."""
    _, answers = probes
    answers["192.0.2.20"] = _outcome("192.0.2.20")
    real = identity.read_identity

    def racing(*a, **kw):
        out = real(*a, **kw)
        text = (data_home / "robots.yaml").read_text()
        (data_home / "robots.yaml").write_text(text + "  NewBie:\n    type: simulated\n")
        return out

    monkeypatch.setattr(identity, "read_identity", racing)
    with pytest.raises(DeviceNameRefused, match="NewBie"):
        devices.add("newbie", "192.0.2.20")
    assert _robots(data_home)["NewBie"] == {"type": "simulated"}


def test_repin_context_lines_name_both_identities() -> None:
    context = RepinContext(name="rosie", old=DevicePin(PIN), new=NEW, address=HOST, host=None)
    text = "\n".join(context.lines())
    assert PIN in text and NEW in text and "never recorded" in text and "unchanged" in text
    with pytest.raises(ValueError):
        RepinContext(extra={"name": "x"})


# ── CLI ──────────────────────────────────────────────────────────────────────────────────────────


def test_cli_add(data_home, probes, capsys) -> None:
    _, answers = probes
    answers["192.0.2.20"] = _outcome("192.0.2.20")
    assert run_device_subcommand(["add", "newbie", "192.0.2.20"]) == 0
    out = capsys.readouterr().out
    assert f"pinned to hardware_id {NEW}" in out and "maxim connect newbie" in out


def test_cli_add_unpinned(data_home, probes, capsys) -> None:
    _, answers = probes
    answers["192.0.2.20"] = _outcome("192.0.2.20", hardware_id=None)
    assert run_device_subcommand(["add", "lite", "192.0.2.20"]) == 2
    assert "lite" not in _robots(data_home)
    assert run_device_subcommand(["add", "lite", "192.0.2.20", "--unpinned"]) == 0
    assert "UNPINNED" in capsys.readouterr().out


@pytest.mark.parametrize(
    "argv",
    [["add", "newbie"], ["add", "newbie", "192.0.2.20", "--yes"], ["repin"], ["repin", "rosie", "--unpinned"]],
)
def test_cli_malformed_add_and_repin_exit_2(data_home, probes, argv, capsys) -> None:
    calls, _ = probes
    assert run_device_subcommand(argv) == 2
    assert calls == []


def test_cli_repin_without_a_terminal_needs_yes(data_home, probes, monkeypatch, capsys) -> None:
    calls, answers = probes
    answers[HOST] = _outcome(HOST)
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    assert run_device_subcommand(["repin", "rosie"]) == 2
    assert "--yes" in capsys.readouterr().err and calls == []
    assert run_device_subcommand(["repin", "rosie", "--yes"]) == 0
    out = capsys.readouterr().out
    assert PIN in out and f"Repinned rosie: hardware_id {NEW}" in out


def test_cli_add_is_quiet_when_a_bare_run_is_unchanged(data_home, probes, capsys) -> None:
    _, answers = probes
    answers["192.0.2.20"] = _outcome("192.0.2.20")
    assert run_device_subcommand(["add", "newbie", "192.0.2.20"]) == 0  # rosie stays primary
    assert "Note:" not in capsys.readouterr().out


@pytest.mark.parametrize(("answer", "code", "pinned"), [("y", 0, NEW), ("n", 2, PIN), ("", 2, PIN)])
def test_cli_repin_asks_at_a_terminal(data_home, probes, monkeypatch, capsys, answer, code, pinned) -> None:
    _, answers = probes
    answers[HOST] = _outcome(HOST)
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _prompt: answer)
    assert run_device_subcommand(["repin", "rosie"]) == code
    assert _robots(data_home)["rosie"]["hardware_id"] == pinned


def test_cli_repin_eof_at_the_prompt_writes_nothing(data_home, probes, monkeypatch, capsys) -> None:
    _, answers = probes
    answers[HOST] = _outcome(HOST)
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)

    def eof(_prompt):
        raise EOFError

    monkeypatch.setattr("builtins.input", eof)
    assert run_device_subcommand(["repin", "rosie"]) == 2
    assert capsys.readouterr().out.endswith("unchanged\n\n")  # the prompt line is ended before the refusal
    assert _robots(data_home)["rosie"]["hardware_id"] == PIN


def test_cli_repin_same_id(data_home, probes, monkeypatch, capsys) -> None:
    _, answers = probes
    answers[HOST] = _outcome(HOST, hardware_id=PIN)
    assert run_device_subcommand(["repin", "rosie", "--yes"]) == 0
    assert "nothing changed" in capsys.readouterr().out


def test_cli_help_lists_add_and_repin(capsys) -> None:
    assert run_device_subcommand(["--help"]) == 0
    out = capsys.readouterr().out
    assert "maxim device add <name> [<host>]" in out and "maxim device repin <name> [<host>] [--yes]" in out
