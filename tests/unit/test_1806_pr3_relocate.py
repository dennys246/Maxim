"""#1806 PR 3 (approach note §3d): ``maxim.devices.relocate`` and ``maxim device relocate`` (owner D32, D33).

The identity decides: only an address whose daemon reports the pin over REST is offered, a cut-short browse or two
robots refuse, and the per-address handler records only exception class names (an AST guard pins its shape). Every
network seam is faked: ``discover`` returns a crafted report and ``probe_daemon`` a crafted status.
"""

from __future__ import annotations

import ast
import inspect
import textwrap
from typing import Any

import pytest
import yaml

from maxim import _offline, devices
from maxim.cli_device import run_device_subcommand
from maxim.devices import _read, _write
from maxim.exceptions import (
    DeviceConfigRefused,
    DeviceIdentityDivergence,
    DeviceRelocateDeclined,
    DeviceUnpinned,
    DeviceUnreachable,
)
from maxim.hardware.reachy import identity
from maxim.hardware.reachy import probe as reachy_probe
from maxim.hardware.reachy.discovery import Advertised, DiscoveredDevice, DiscoveryReport, RelocateContext

PIN = "0123456789abcdef"
OTHER = "fedcba9876543210"
OLD = "192.168.1.10"
NEW = "192.168.1.20"
PLANTED = "PLANTED-daemon-text-91c2"

REGISTRY = f"""robots:
  rosie:
    type: reachy_mini
    hardware_id: "{PIN}"
    config: {{host: {OLD}}}
  named:
    type: reachy_mini
    hardware_id: "{OTHER}"
    hostname: rosie.lan
  loose:
    type: reachy_mini
    config: {{host: 192.168.1.11}}
  tun:
    type: reachy_mini
    hardware_id: "{OTHER}"
    config: {{host: 192.168.1.12, tunnel: true}}
  onboard:
    type: reachy_mini
    hardware_id: "{OTHER}"
    config: {{connection_mode: localhost_only}}
  sim:
    type: simulated
"""


@pytest.fixture
def home(tmp_path, monkeypatch):
    from maxim.utils.paths import _reset_caches

    monkeypatch.setenv("MAXIM_DATA_HOME", str(tmp_path))
    _reset_caches()
    (tmp_path / "robots.yaml").write_text(REGISTRY)
    yield tmp_path
    _reset_caches()


@pytest.fixture
def net(monkeypatch):
    """``answers``: address -> ProbeOutcome (absent: unreachable). ``report``: what ``discover`` returns."""
    state: dict[str, Any] = {"answers": {}, "report": DiscoveryReport(), "discovered": 0, "probed": []}

    def probe_daemon(target, **_kw):
        state["probed"].append(target)
        return state["answers"].get(target) or reachy_probe.ProbeOutcome(
            target=target, failure="tcp", error=f"refused {PLANTED}"
        )

    def discover(timeout=5.0):
        state["discovered"] += 1
        return state["report"]

    monkeypatch.setattr(reachy_probe, "probe_daemon", probe_daemon)
    monkeypatch.setattr(identity, "proxy_refusal", lambda _address: None)
    monkeypatch.setattr(_read, "discover", discover)
    return state


def _outcome(address: str, hardware_id: str | None = PIN, wlan_ip: str | None = None, **over: Any):
    fields: dict[str, Any] = {
        "target": address,
        "address": address,
        "version": "1.8.3",
        "state": "running",
        "hardware_id": hardware_id,
        "wlan_ip": wlan_ip if wlan_ip is not None else address,
        "robot_name": "reachy_mini",
        "simulation_enabled": False,
        "mockup_sim_enabled": False,
        "sdk_version": (1, 8),
        "daemon_version": (1, 8),
        "era": "match",
    }
    fields.update(over)
    return reachy_probe.ProbeOutcome(**fields)


def _device(*reachable: str, claimed: str | None = None, name: str = "reachy_mini") -> DiscoveredDevice:
    return DiscoveredDevice(instance=Advertised(name), addresses=reachable, reachable=reachable, claimed_id=claimed)


def _robots(home) -> dict:
    return yaml.safe_load((home / "robots.yaml").read_text())["robots"]


def _never(_context: RelocateContext) -> bool:
    raise AssertionError("confirm must not be asked")


# ── step 1: refusals ─────────────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("name", "raised"),
    [
        ("loose", DeviceUnpinned),
        ("tun", DeviceConfigRefused),
        ("onboard", DeviceConfigRefused),
        ("sim", DeviceConfigRefused),
    ],
)
def test_unrelocatable_entries_are_refused(home, net, name, raised) -> None:
    with pytest.raises(raised):
        devices.relocate(name, confirm=_never)
    assert net["probed"] == [] and net["discovered"] == 0


def test_offline_is_refused_chained_and_booked(home, net, monkeypatch) -> None:
    monkeypatch.setattr(_offline, "is_offline", lambda: True)
    before = len(_offline.ledger())
    with pytest.raises(DeviceUnreachable) as info:
        devices.relocate("rosie", confirm=_never)
    assert isinstance(info.value.__cause__, _offline.OfflineRefusal)
    assert len(_offline.ledger()) == before + 1 and net["probed"] == []


# ── step 2: the current address first ───────────────────────────────────────────────────────────────────────────


def test_the_pin_at_the_current_host_changes_nothing_and_browses_nothing(home, net) -> None:
    net["answers"][OLD] = _outcome(OLD)
    before = (home / "robots.yaml").read_text()
    entry = devices.relocate("rosie", confirm=_never)
    assert entry.host == OLD and net["discovered"] == 0
    assert (home / "robots.yaml").read_text() == before


# ── steps 3–5: candidates and matches ───────────────────────────────────────────────────────────────────────────


def test_one_robot_is_confirmed_reread_and_written(home, net) -> None:
    net["answers"][NEW] = _outcome(NEW)
    net["report"] = DiscoveryReport(devices=(_device(NEW, claimed=PIN), _device("192.168.1.30", claimed=OTHER)))
    seen: list[RelocateContext] = []

    def confirm(context: RelocateContext) -> bool:
        seen.append(context)
        return True

    entry = devices.relocate("rosie", confirm=confirm)
    assert entry.host == NEW and _robots(home)["rosie"]["config"]["host"] == NEW
    (context,) = seen
    assert (context.address, context.old_host, context.pin, context.skipped_other_claim) == (NEW, OLD, PIN, 1)
    assert isinstance(context.advertised_name, Advertised)
    assert net["probed"].count(NEW) == 2  # read, then re-read after confirming (§4.2)
    assert "192.168.1.30" not in net["probed"]  # another claim is counted, never tried


def test_a_hostname_is_kept_and_host_overrides_it(home, net) -> None:
    net["answers"][NEW] = _outcome(NEW, hardware_id=OTHER)
    net["report"] = DiscoveryReport(devices=(_device(NEW),))
    contexts: list[RelocateContext] = []
    devices.relocate("named", confirm=lambda c: contexts.append(c) or True)
    raw = _robots(home)["named"]
    assert raw["hostname"] == "rosie.lan" and raw["config"] == {"host": NEW}
    assert "hostname: rosie.lan stays" in " ".join(contexts[0].lines())


def test_declined_writes_nothing(home, net) -> None:
    net["answers"][NEW] = _outcome(NEW)
    net["report"] = DiscoveryReport(devices=(_device(NEW),))
    before = (home / "robots.yaml").read_text()
    with pytest.raises(DeviceRelocateDeclined):
        devices.relocate("rosie", confirm=lambda _c: False)
    assert (home / "robots.yaml").read_text() == before


def test_a_truncated_report_refuses_before_any_read(home, net) -> None:
    net["answers"][NEW] = _outcome(NEW)
    net["report"] = DiscoveryReport(devices=(_device(NEW, claimed=PIN),), unresolved_records=1)
    with pytest.raises(DeviceIdentityDivergence) as info:
        devices.relocate("rosie", confirm=_never)
    assert "unresolved records 1" in str(info.value) and NEW not in net["probed"]
    assert "repin rosie" in info.value.fix_hint
    assert info.value.__context__ is None


def test_more_qualifying_addresses_than_verified_refuses(home, net) -> None:
    many = tuple(f"192.168.1.{i}" for i in range(40, 45))
    net["report"] = DiscoveryReport(devices=tuple(_device(a) for a in many))
    with pytest.raises(DeviceIdentityDivergence):
        devices.relocate("rosie", confirm=_never)
    assert not set(many) & set(net["probed"])


def test_two_robots_with_the_pin_refuse(home, net) -> None:
    net["answers"][NEW] = _outcome(NEW)
    net["answers"]["192.168.1.21"] = _outcome("192.168.1.21")
    net["report"] = DiscoveryReport(devices=(_device(NEW), _device("192.168.1.21")))
    with pytest.raises(DeviceIdentityDivergence) as info:
        devices.relocate("rosie", confirm=_never)
    assert "2 robots" in str(info.value)


def test_one_robot_on_two_addresses_keeps_its_verified_wlan_ip(home, net) -> None:
    eth = "192.168.1.21"
    net["answers"][eth] = _outcome(eth, wlan_ip=NEW)
    net["answers"][NEW] = _outcome(NEW, wlan_ip=NEW)
    net["report"] = DiscoveryReport(devices=(_device(eth, NEW, claimed=PIN),))
    entry = devices.relocate("rosie", confirm=lambda _c: True)
    assert entry.host == NEW


def test_an_unverified_wlan_ip_is_never_saved(home, net) -> None:
    net["answers"][NEW] = _outcome(NEW, wlan_ip="192.168.1.99")
    net["report"] = DiscoveryReport(devices=(_device(NEW),))
    assert devices.relocate("rosie", confirm=lambda _c: True).host == NEW


def test_none_matching_lists_class_names_never_daemon_text(home, net) -> None:
    net["answers"]["192.168.1.31"] = _outcome("192.168.1.31", hardware_id=OTHER)
    net["report"] = DiscoveryReport(devices=(_device(NEW), _device("192.168.1.31")))
    with pytest.raises(DeviceUnreachable) as info:
        devices.relocate("rosie", confirm=_never)
    message = str(info.value)
    assert f"{NEW} (DeviceUnreachable)" in message and f"192.168.1.31 (hardware_id {OTHER})" in message
    assert PLANTED not in message and PLANTED not in info.value.fix_hint
    assert info.value.fix_hint.index("network or DHCP") < info.value.fix_hint.index("repin")
    assert info.value.__context__ is None and info.value.__cause__ is None


def test_the_reread_must_still_match(home, net, monkeypatch) -> None:
    net["answers"][NEW] = _outcome(NEW)
    net["report"] = DiscoveryReport(devices=(_device(NEW),))
    before = (home / "robots.yaml").read_text()

    def confirm(_context: RelocateContext) -> bool:
        net["answers"][NEW] = _outcome(NEW, hardware_id=OTHER)  # the address changed hands while the operator read
        return True

    with pytest.raises(DeviceIdentityDivergence):
        devices.relocate("rosie", confirm=confirm)
    assert (home / "robots.yaml").read_text() == before


def test_an_offline_refusal_inside_the_loop_propagates(home, net, monkeypatch) -> None:
    """§3d build check: the latch's ``OfflineRefusal`` is a ``RuntimeError``, not a ``DeviceConnectRefused``, so the
    per-address handler cannot absorb it."""
    net["report"] = DiscoveryReport(devices=(_device(NEW),))

    def offline_probe(target, **_kw):
        if target == NEW:
            raise _offline.OfflineRefusal("offline (test): socket.connect refused")
        return reachy_probe.ProbeOutcome(target=target, failure="tcp", error="x")

    monkeypatch.setattr(reachy_probe, "probe_daemon", offline_probe)
    with pytest.raises(_offline.OfflineRefusal):
        devices.relocate("rosie", confirm=_never)


def test_no_device_state_write(home, net, monkeypatch) -> None:
    from maxim.hardware import device_state

    net["answers"][NEW] = _outcome(NEW)
    net["report"] = DiscoveryReport(devices=(_device(NEW),))
    monkeypatch.setattr(device_state, "forget_identity", lambda *_a: pytest.fail("no device_state write (D25)"))
    monkeypatch.setattr(
        device_state, "record_verified", lambda *_a, **_k: pytest.fail("no device_state write"), raising=False
    )
    devices.relocate("rosie", confirm=lambda _c: True)


# ── the handler's positive shape (D3d4-2, D3d5-3, D3d6-3) ───────────────────────────────────────────────────────


def _relocate_tree() -> ast.FunctionDef:
    tree = ast.parse(textwrap.dedent(inspect.getsource(_write.relocate)))
    (fn,) = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    return fn


def test_the_per_address_handler_records_only_a_class_name() -> None:
    fn = _relocate_tree()
    handled = [t for t in ast.walk(fn) if isinstance(t, (ast.Try, ast.TryStar)) and any(
        isinstance(h.type, ast.Name) and h.type.id == "DeviceConnectRefused" for h in t.handlers
    )]  # fmt: skip
    (loop_try,) = [t for t in handled if any(isinstance(p, ast.For) and t in ast.walk(p) for p in ast.walk(fn))]
    assert type(loop_try) is ast.Try and not loop_try.orelse and not loop_try.finalbody
    (handler,) = loop_try.handlers
    assert isinstance(handler.type, ast.Name) and handler.type.id == "DeviceConnectRefused" and handler.name == "e"
    body = [ast.unparse(stmt) for stmt in handler.body]
    assert body in (
        ["failures.append((addr, type(e).__name__))"],
        ["failures.append((addr, type(e).__name__))", "continue"],
    )
    binds = [
        n for n in ast.walk(fn)
        if isinstance(n, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.NamedExpr))
        and any(isinstance(t, ast.Name) and t.id == "failures" for t in ast.walk(n.targets[0] if isinstance(n, ast.Assign) else n.target))
    ]  # fmt: skip
    assert len(binds) == 1 and isinstance(binds[0], ast.Assign) and ast.unparse(binds[0].value) == "[]"
    loops_and_withs = [n for n in ast.walk(fn) if isinstance(n, (ast.For, ast.With, ast.comprehension))]
    assert not any(
        isinstance(t, ast.Name) and t.id == "failures"
        for n in loops_and_withs
        for t in ast.walk(getattr(n, "target", n))
        if isinstance(n, (ast.For, ast.comprehension))
    )


@pytest.mark.parametrize(
    "mutation",
    [
        ("failures.append((addr, type(e).__name__))", "failures.append((addr, str(e)))"),
        (
            "failures.append((addr, type(e).__name__))",
            "failures.append((addr, type(e).__name__)); logger.exception('x')",
        ),
        ("failures = []", "failures = Recorder()"),
    ],
)
def test_the_handler_guard_sees_a_mutation(mutation, monkeypatch) -> None:
    """Deletion probe: each mutation of the shipped shape turns the guard red."""
    old, new = mutation
    source = textwrap.dedent(inspect.getsource(_write.relocate))
    assert old in source
    mutated = ast.parse(source.replace(old, new, 1))
    monkeypatch.setitem(
        globals(), "_relocate_tree", lambda: next(n for n in mutated.body if isinstance(n, ast.FunctionDef))
    )
    with pytest.raises(AssertionError):
        test_the_per_address_handler_records_only_a_class_name()


# ── the CLI ─────────────────────────────────────────────────────────────────────────────────────────────────────


def test_cli_relocate_needs_a_terminal_or_yes(home, net, monkeypatch, capsys) -> None:
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    assert run_device_subcommand(["relocate", "rosie"]) == 2
    assert "--yes" in capsys.readouterr().err and net["probed"] == []


def test_cli_relocate_yes_prints_the_context_and_writes(home, net, capsys) -> None:
    net["answers"][NEW] = _outcome(NEW)
    net["report"] = DiscoveryReport(devices=(_device(NEW, name="kitchen-robot"),))
    assert run_device_subcommand(["relocate", "rosie", "--yes"]) == 0
    out = capsys.readouterr().out
    assert f"host: new    {NEW}" in out and "kitchen-robot (advertised, unverified)" in out
    assert f"Relocated rosie: host {NEW}" in out


def test_cli_relocate_refusal_exits_2(home, net, capsys) -> None:
    assert run_device_subcommand(["relocate", "loose", "--yes"]) == 2
    assert "repin loose" in capsys.readouterr().err
