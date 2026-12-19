"""#1806 PR 1d-ii: the ``maxim.devices`` read verbs, ``open_controller`` and ``maxim device list|show|check``.

Every network seam is a fake: ``probe.probe_daemon`` is patched, and no test dials anything.
"""

from __future__ import annotations

import copy
import json
import pickle

import pytest

from maxim import devices
from maxim.cli_device import run_device_subcommand
from maxim.exceptions import (
    DeviceAddressless,
    DeviceIdentityMismatch,
    DeviceNotFound,
    DeviceUnpinned,
    DeviceUnreachable,
)
from maxim.hardware import device_state
from maxim.hardware.devices_types import DeviceEntry, DevicePin, ResolvedDevice
from maxim.hardware.reachy import identity
from maxim.hardware.reachy import probe as reachy_probe

PIN = "0123456789abcdef"
HOST = "192.0.2.10"
CACHED = "192.0.2.77"

REGISTRY = f"""robots:
  rosie:
    type: reachy_mini
    primary: true
    hardware_id: "{PIN}"
    config: {{host: {HOST}}}
  bob:
    type: reachy_mini
    config: {{}}
  carl:
    type: reachy_mini
    config: {{host: {HOST}, robot_name: carl}}
  tunny:
    type: reachy_mini
    hardware_id: "{PIN}"
    config: {{host: {HOST}, tunnel: true}}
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
    """Patch the probe: ``answers`` maps a target to its outcome (default: unreachable); records every target."""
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


# ── entries / get ─────────────────────────────────────────────────────────────────────────────────


def test_entries_are_read_only_copies_in_file_order(data_home) -> None:
    found = devices.entries()
    assert [e.name for e in found] == ["rosie", "bob", "carl", "tunny", "sim"]
    rosie = found[0]
    assert rosie.pin == DevicePin(PIN) and rosie.host == HOST and rosie.primary and rosie.link == "network"
    assert found[3].link == "tunnel"
    with pytest.raises(TypeError):
        rosie.config["host"] = "192.0.2.99"  # type: ignore[index]
    assert copy.deepcopy(rosie) == rosie and pickle.loads(pickle.dumps(rosie)) == rosie


def test_entry_config_is_a_copy_not_a_view(data_home) -> None:
    from maxim.hardware.config import RobotConfig

    raw = RobotConfig.from_dict("x", {"type": "simulated", "config": {"nested": {"a": 1}}})
    entry = DeviceEntry.from_robot_config(raw)
    raw.config["nested"]["a"] = 2
    assert entry.config["nested"] == {"a": 1}


def test_get_matches_exactly_and_never_falls_back_to_the_primary(data_home) -> None:
    assert devices.get("bob").name == "bob"
    with pytest.raises(DeviceNotFound, match="entries: bob, carl, rosie, sim, tunny"):
        devices.get("reachy_mini")
    with pytest.raises(DeviceNotFound):
        devices.get("")


def test_extra_keys_may_not_shadow_fields() -> None:
    with pytest.raises(ValueError, match="collide"):
        DeviceEntry(extra={"name": "x"})
    with pytest.raises(ValueError, match="collide"):
        ResolvedDevice(extra={"via": "x"})


# ── resolve ──────────────────────────────────────────────────────────────────────────────────────


def test_resolve_a_pinned_entry_at_its_host(data_home, probes) -> None:
    calls, answers = probes
    answers[HOST] = _outcome(HOST)
    found = devices.resolve("rosie")
    assert (found.via, found.address, found.verified) == ("host", HOST, True)
    assert calls == [HOST]


def test_resolve_falls_back_to_the_last_verified_address_only_when_unreachable(data_home, probes) -> None:
    calls, answers = probes
    device_state.record_last_good(DevicePin(PIN), CACHED)
    answers[CACHED] = _outcome(CACHED)
    found = devices.resolve("rosie")
    assert (found.via, found.address, found.verified) == ("cache", CACHED, True)
    assert calls == [HOST, CACHED]


def test_resolve_never_routes_around_an_identity_mismatch(data_home, probes) -> None:
    calls, answers = probes
    device_state.record_last_good(DevicePin(PIN), CACHED)
    answers[HOST] = _outcome(HOST, hardware_id="fedcba9876543210")
    answers[CACHED] = _outcome(CACHED)
    with pytest.raises(DeviceIdentityMismatch):
        devices.resolve("rosie")
    assert calls == [HOST]  # D6: an identity refusal is final; the cache is never tried


def test_resolve_names_both_candidates_when_both_are_unreachable(data_home, probes) -> None:
    device_state.record_last_good(DevicePin(PIN), CACHED)
    with pytest.raises(DeviceUnreachable, match=f"{HOST}.*last verified address {CACHED}"):
        devices.resolve("rosie")


def test_resolve_changes_nothing(data_home, probes) -> None:
    _, answers = probes
    answers[HOST] = _outcome(HOST)
    before = (data_home / "robots.yaml").read_text()
    devices.resolve("rosie")
    assert (data_home / "robots.yaml").read_text() == before
    assert not device_state.device_state_path().exists()  # only a session-verified connect records an address


def test_resolve_refuses_the_proxy_the_connect_would_refuse(data_home, probes, monkeypatch) -> None:
    from maxim.exceptions import DeviceConfigRefused, DeviceLocalRefused

    _, answers = probes
    answers[HOST] = _outcome(HOST)
    monkeypatch.setattr(identity, "proxy_refusal", lambda address: DeviceLocalRefused(f"proxied {address}"))
    with pytest.raises(DeviceConfigRefused, match=f"proxied {HOST}"):
        devices.resolve("rosie")


def test_resolve_is_strict_about_unpinned_entries(data_home, probes, monkeypatch) -> None:
    calls, answers = probes
    monkeypatch.setenv("MAXIM_ROBOT_NAME", "alice")  # the legacy chain must never supply an address (§3.1 N6-1)
    with pytest.raises(DeviceUnpinned):
        devices.resolve("carl")
    with pytest.raises(DeviceAddressless):
        devices.resolve("bob", unpinned=True)
    answers[HOST] = _outcome(HOST, hardware_id=None)
    found = devices.resolve("carl", unpinned=True)
    assert (found.via, found.address, found.verified) == ("unpinned", HOST, False)
    assert calls == [HOST]


def test_resolve_an_unreachable_unpinned_entry_raises(data_home, probes) -> None:
    with pytest.raises(DeviceUnreachable, match="robot 'carl'"):
        devices.resolve("carl", unpinned=True)


def test_resolve_never_opens_a_tunnel_or_probes_a_simulated_robot(data_home, probes) -> None:
    calls, _ = probes
    assert devices.resolve("tunny").via == "tunnel"
    assert devices.resolve("sim", unpinned=True).via == "not_probed"
    assert calls == []


def test_resolve_unknown_name(data_home, probes) -> None:
    with pytest.raises(DeviceNotFound):
        devices.resolve("nobody")


# ── check ────────────────────────────────────────────────────────────────────────────────────────


def test_check_rows_are_doctors_rows(data_home, probes) -> None:
    from maxim.doctor.checks import check_robot_reachable
    from maxim.doctor.platform_detect import detect_platform

    _, answers = probes
    answers[HOST] = _outcome(HOST)
    report = devices.check()
    assert report.sections[0][0] == "Robots"
    assert report.all_checks == check_robot_reachable(detect_platform())
    one = devices.check("bob")
    assert [(r.name, r.status) for r in one.all_checks] == [("robot:bob", "warn")]
    assert "no address" in one.all_checks[0].message


def test_check_unknown_name(data_home) -> None:
    with pytest.raises(DeviceNotFound):
        devices.check("nobody")


# ── open_controller ──────────────────────────────────────────────────────────────────────────────


class _FakeRegistry:
    connected: list[dict] = []
    steps: list[str] = []
    answer: object = None

    def discover_plugins(self) -> None:
        type(self).steps.append("discover")

    def register_builtin_types(self) -> None:
        type(self).steps.append("builtins")

    def connect_robot(self, **kw):
        type(self).steps.append("connect")
        type(self).connected.append(kw)
        return type(self).answer


@pytest.fixture
def fake_registry(monkeypatch):
    import maxim.hardware.registry as registry_module

    _FakeRegistry.connected = []
    _FakeRegistry.steps = []
    _FakeRegistry.answer = None
    monkeypatch.setattr(registry_module, "RobotRegistry", _FakeRegistry)
    return _FakeRegistry


def test_open_controller_connects_with_the_pin_and_never_returns_none(data_home, fake_registry) -> None:
    with pytest.raises(DeviceUnreachable, match="did not connect"):
        devices.open_controller("rosie", timeout=1.0)
    (call,) = fake_registry.connected
    assert call["robot_id"] == "rosie" and call["robot_type"] == "reachy_mini"
    assert call["expected_identity"] == DevicePin(PIN) and call["config"]["host"] == HOST
    assert fake_registry.steps == ["discover", "builtins", "connect"]  # built-ins win over plugins (D18)
    fake_registry.answer = sentinel = object()
    assert devices.open_controller("rosie") is sentinel


def test_open_controller_refuses_before_the_registry(data_home, fake_registry) -> None:
    with pytest.raises(DeviceUnpinned):
        devices.open_controller("carl")
    with pytest.raises(DeviceAddressless):
        devices.open_controller("bob", unpinned=True)
    with pytest.raises(DeviceNotFound):
        devices.open_controller("nobody")
    assert fake_registry.connected == []


# ── the CLI shell ────────────────────────────────────────────────────────────────────────────────


def test_cli_list_and_show(data_home, capsys) -> None:
    assert run_device_subcommand(["list"]) == 0
    out = capsys.readouterr().out
    assert f"* rosie  type=reachy_mini  pin={PIN}  host {HOST}" in out and "pin=UNPINNED" in out
    assert run_device_subcommand(["show", "rosie", "--json"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["hardware_id"] == PIN and shown["config"] == {"host": HOST}
    assert run_device_subcommand(["list", "--json"]) == 0
    assert [e["name"] for e in json.loads(capsys.readouterr().out)][:2] == ["rosie", "bob"]


@pytest.mark.parametrize(
    "argv",
    [["show"], ["show", "nobody"], ["check", "nobody"], ["frob"], ["list", "x"], ["show", "a", "b"], []],
)
def test_cli_refusals_exit_2(data_home, argv, capsys) -> None:
    assert run_device_subcommand(argv) == 2


def test_cli_check_exit_code_follows_the_worst_row(data_home, probes, capsys) -> None:
    assert run_device_subcommand(["check", "bob"]) == 0  # a warn row
    assert run_device_subcommand(["check", "rosie"]) == 1  # pinned + unreachable: the run refuses, so a fail row
    capsys.readouterr()
    assert run_device_subcommand(["check", "rosie", "--json"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["worst_status"] == "fail"
    assert [c["name"] for c in report["sections"][0]["checks"]] == ["robot:rosie"]


def test_cli_broken_registry_exits_2(data_home, capsys) -> None:
    (data_home / "robots.yaml").write_text("robots:\n  x:\n    bogus: 1\n")
    assert run_device_subcommand(["list"]) == 2
    assert "unknown key" in capsys.readouterr().err


def test_cli_help(capsys) -> None:
    assert run_device_subcommand(["--help"]) == 0
    assert "not leader/peer nodes" in capsys.readouterr().out


def test_main_dispatches_device(data_home, capsys) -> None:
    from maxim.cli import _dispatch_tool_cli

    assert _dispatch_tool_cli(["device", "list"]) == 0
    assert "rosie" in capsys.readouterr().out


# ── review 1d-ii E-S3: the branches the first tests left unexercised ──────────────────────────────

LOCAL_REGISTRY = f"""robots:
  onboard:
    type: reachy_mini
    hardware_id: "{PIN}"
    config: {{connection_mode: localhost_only}}
  lite:
    type: reachy_mini
    config: {{connection_mode: localhost_only, robot_name: lite}}
  nowhere:
    type: reachy_mini
    hardware_id: "{PIN}"
    config: {{}}
  named:
    type: reachy_mini
    hostname: carl.lan
    config: {{}}
"""


@pytest.fixture
def local_home(data_home):
    (data_home / "robots.yaml").write_text(LOCAL_REGISTRY)
    return data_home


def test_localhost_only_entries_resolve_at_loopback_and_never_use_the_cache(local_home, probes, monkeypatch) -> None:
    calls, answers = probes
    device_state.record_last_good(DevicePin(PIN), CACHED)
    answers["127.0.0.1"] = _outcome("127.0.0.1")
    pinned = devices.resolve("onboard")
    assert (pinned.via, pinned.address, pinned.verified) == ("local", "127.0.0.1", True)
    unpinned = devices.resolve("lite", unpinned=True)
    assert (unpinned.via, unpinned.verified) == ("local", False)
    assert calls == ["127.0.0.1", "127.0.0.1"]
    answers.clear()
    with pytest.raises(DeviceUnreachable):
        devices.resolve("onboard")
    assert CACHED not in calls  # a local link has no second candidate


def test_a_pinned_entry_with_no_address_is_refused_before_any_probe(local_home, probes) -> None:
    from maxim.exceptions import DeviceConfigRefused

    calls, _ = probes
    with pytest.raises(DeviceConfigRefused, match="has no address"):
        devices.resolve("nowhere")
    assert calls == []


def test_only_a_typed_host_is_an_explicit_host_for_an_unpinned_probe(data_home, local_home, monkeypatch) -> None:
    seen: list[tuple[str, bool]] = []

    def fake(target, *, explicit_host=False, **_kw):
        seen.append((target, explicit_host))
        return _outcome(target, hardware_id=None)

    monkeypatch.setattr(reachy_probe, "probe_daemon", fake)
    devices.resolve("named", unpinned=True)
    (data_home / "robots.yaml").write_text(REGISTRY)
    devices.resolve("carl", unpinned=True)
    assert seen == [("carl.lan", False), (HOST, True)]


@pytest.mark.parametrize(
    "over",
    [{"era": "minor_drift"}, {"era": "sdk_missing"}, {"state": "starting"}, {"failure": "status", "hardware_id": None}],
)
def test_unpinned_resolve_checks_reachability_only(data_home, probes, over) -> None:
    """As the unpinned connect's pre-check (review W3): drift, a non-running daemon or an unreadable status are
    reported in the outcome, never refused; only an unreachable daemon is."""
    _, answers = probes
    answers[HOST] = _outcome(HOST, **{"hardware_id": None, **over})
    found = devices.resolve("carl", unpinned=True)
    assert (found.via, found.address, found.verified) == ("unpinned", HOST, False)


def test_unpinned_ipv6_host_is_dialled_as_given(data_home, probes) -> None:
    _, answers = probes
    (data_home / "robots.yaml").write_text("robots:\n  six:\n    type: reachy_mini\n    config: {host: 'fd00::5'}\n")
    answers["fd00::5"] = reachy_probe.ProbeOutcome(target="fd00::5", failure="unsupported", error="IPv6")
    found = devices.resolve("six", unpinned=True)
    assert (found.via, found.address) == ("unpinned", None)


def test_pinned_localhost_only_with_local_media_is_refused_as_the_connect_refuses(
    local_home, probes, monkeypatch
) -> None:
    """Review W1: the onboard media rule is the connect's, and needs no network."""
    from maxim.exceptions import DeviceConfigRefused

    calls, answers = probes
    monkeypatch.setattr(identity, "onboard_proven", lambda _pin: False)
    (local_home / "robots.yaml").write_text(
        f'robots:\n  onboard:\n    type: reachy_mini\n    hardware_id: "{PIN}"\n'
        "    config: {connection_mode: localhost_only, media_backend: local}\n"
    )
    with pytest.raises(DeviceConfigRefused, match="reads THIS host's camera"):
        devices.resolve("onboard")
    assert calls == []
    monkeypatch.setattr(identity, "onboard_proven", lambda _pin: True)
    answers["127.0.0.1"] = _outcome("127.0.0.1")
    assert devices.resolve("onboard").verified


def test_a_pinned_type_that_cannot_take_the_pin_is_refused(data_home, probes) -> None:
    """Review W4: the registry's pinned_type_refusal, as doctor and the connect."""
    from maxim.exceptions import DeviceConnectRefused, RobotsConfigError

    (data_home / "robots.yaml").write_text(f'robots:\n  ghost:\n    type: nosuchtype\n    hardware_id: "{PIN}"\n')
    with pytest.raises((DeviceConnectRefused, RobotsConfigError)):
        devices.resolve("ghost")


def test_resolve_is_refused_offline(data_home, probes, monkeypatch) -> None:
    from maxim import _offline

    calls, _ = probes
    monkeypatch.setattr(_offline, "is_offline", lambda: True)
    with pytest.raises(DeviceUnreachable, match="offline"):
        devices.resolve("rosie")
    assert calls == []


def test_check_tries_the_last_verified_address_as_the_run_does(data_home, probes) -> None:
    """Review W2: a stale host: with a working cached address is ok in doctor/check, as resolve and the connect."""
    calls, answers = probes
    device_state.record_last_good(DevicePin(PIN), CACHED)
    answers[CACHED] = _outcome(CACHED)
    (row,) = devices.check("rosie").all_checks
    assert row.status == "ok", row
    assert "last verified address" in row.message
    assert calls == [HOST, CACHED]
    answers[HOST] = _outcome(HOST, hardware_id="fedcba9876543210")
    (row,) = devices.check("rosie").all_checks
    assert row.status == "fail" and "mismatch" in row.message  # an identity refusal at host: is never routed around


def test_resolved_device_extra_is_a_read_only_copy() -> None:
    nested = {"a": [1]}
    found = ResolvedDevice(extra={"k": nested})
    nested["a"].append(2)
    assert found.extra == {"k": {"a": [1]}}
    with pytest.raises(TypeError):
        found.extra["k"] = 1  # type: ignore[index]


def test_open_controller_warns_that_it_opens_a_session(data_home, fake_registry, caplog) -> None:
    fake_registry.answer = object()
    with caplog.at_level("WARNING", logger="maxim.devices._read"):
        devices.open_controller("rosie")
    assert "opens a daemon session" in caplog.text


def test_cli_check_without_a_name_exits_2_on_a_broken_registry(data_home, capsys) -> None:
    (data_home / "robots.yaml").write_text("robots:\n  x:\n    bogus: 1\n")
    assert run_device_subcommand(["check"]) == 2
    assert devices.check().all_checks[0].status == "warn"  # the library keeps doctor's row


@pytest.mark.parametrize("argv", [["--json"], ["show", "--unpinned"], ["list", "-x"]])
def test_cli_flags_alone_or_unknown_exit_2(data_home, argv, capsys) -> None:
    assert run_device_subcommand(argv) == 2
    assert "Traceback" not in capsys.readouterr().err


def test_cli_list_shows_where_a_connect_looks(data_home, capsys) -> None:
    """Review A4: the address column is the address rule (localhost_only with a host: still dials 127.0.0.1)."""
    (data_home / "robots.yaml").write_text(
        f'robots:\n  onboard:\n    type: reachy_mini\n    hardware_id: "{PIN}"\n'
        f"    config: {{connection_mode: localhost_only, host: {HOST}}}\n"
        "  named:\n    type: reachy_mini\n    hostname: carl.lan\n    config: {}\n"
        "  mdns:\n    type: reachy_mini\n    config: {robot_name: my_bot}\n"
        f"  tunny:\n    type: reachy_mini\n    config: {{host: {HOST}, tunnel: true}}\n"
        "  sim:\n    type: simulated\n"
    )
    assert run_device_subcommand(["list"]) == 0
    out = capsys.readouterr().out
    assert "onboard" in out and "127.0.0.1 (localhost_only)" in out and f"host {HOST}" not in out.split("\n")[0]
    assert "hostname carl.lan" in out and "my-bot.local (mDNS)" in out
    assert f"127.0.0.1 via an SSH tunnel to {HOST}" in out and "not networked" in out


def test_entries_differing_only_in_config_are_not_equal() -> None:
    assert DeviceEntry(name="a", config={"host": "x"}) != DeviceEntry(name="a", config={"host": "y"})


def test_check_names_an_identity_refusal_at_the_cached_address(data_home, probes, caplog) -> None:
    """Review W-N1: host: unreachable and the last verified address answers as another robot: the row says so."""
    _, answers = probes
    device_state.record_last_good(DevicePin(PIN), CACHED)
    answers[CACHED] = _outcome(CACHED, hardware_id="fedcba9876543210")
    with caplog.at_level("DEBUG"):
        (row,) = devices.check("rosie").all_checks
    assert row.status == "fail" and "mismatch" in row.message and CACHED in row.message
    walk = [r for r in caplog.records if r.name == "maxim.hardware.reachy.identity"]
    assert walk and all(r.levelname == "DEBUG" for r in walk)  # quiet: the row reports it (review D-N1)


def test_cli_list_tunnel_without_host(data_home, capsys) -> None:
    (data_home / "robots.yaml").write_text("robots:\n  t:\n    type: reachy_mini\n    config: {tunnel: true}\n")
    assert run_device_subcommand(["list"]) == 0
    assert "tunnel (no host:)" in capsys.readouterr().out


def test_unpinned_first_candidate_is_the_controllers_rule() -> None:
    """Review N-D1: one unpinned address rule for the controller's pre-check and resolve."""
    assert identity.unpinned_first_candidate(host=None, hostname=None, daemon_name="my_bot", local_link=True) == (
        reachy_probe.DialTarget("127.0.0.1", False)
    )
    assert identity.unpinned_first_candidate(host=None, hostname=None, daemon_name="my_bot", local_link=False) == (
        reachy_probe.DialTarget("my-bot.local", False)
    )
    assert identity.unpinned_first_candidate(host=None, hostname=None, daemon_name=None, local_link=False) is None


def test_check_reports_the_fallback_in_its_row_not_the_log(data_home, probes, caplog) -> None:
    """Review D1: doctor's walk is quiet, and the cache-hit note names the first candidate's own refusal."""
    _, answers = probes
    device_state.record_last_good(DevicePin(PIN), CACHED)
    answers[HOST] = _outcome(HOST, state="stopped")  # host: answered, but its daemon is not running
    answers[CACHED] = _outcome(CACHED)
    with caplog.at_level("WARNING"):
        (row,) = devices.check("rosie").all_checks
    assert row.status == "ok"
    assert f"at its last verified address; {HOST}:" in row.message and "stopped" in row.message
    assert "did not answer" not in row.message
    assert not [r for r in caplog.records if r.name.startswith("maxim.hardware.reachy")]


def test_check_says_when_both_candidates_were_unreachable(data_home, probes) -> None:
    device_state.record_last_good(DevicePin(PIN), CACHED)
    (row,) = devices.check("rosie").all_checks
    assert row.status == "fail" and "its last verified address was also unreachable" in row.message
    device_state.device_state_path().unlink()
    (row,) = devices.check("rosie").all_checks
    assert "last verified address" not in row.message  # no cache, no note


def test_open_controller_timeout_precedence(data_home, fake_registry, monkeypatch) -> None:
    """Review D2: an explicit timeout= wins; otherwise $MAXIM_ROBOT_TIMEOUT, else 30 s."""
    fake_registry.answer = object()
    monkeypatch.setenv("MAXIM_ROBOT_TIMEOUT", "7")
    devices.open_controller("rosie", timeout=3.0)
    devices.open_controller("rosie")
    monkeypatch.delenv("MAXIM_ROBOT_TIMEOUT")
    devices.open_controller("rosie")
    assert [c["timeout"] for c in fake_registry.connected] == [3.0, 7.0, 30.0]


def test_cli_messages_for_unknown_options_and_addressless_entries(data_home, capsys) -> None:
    assert run_device_subcommand(["list", "--frob"]) == 2
    assert "unknown option(s) --frob" in capsys.readouterr().err
    assert run_device_subcommand(["list"]) == 0
    assert "bob  type=reachy_mini  pin=UNPINNED  no address" in capsys.readouterr().out
