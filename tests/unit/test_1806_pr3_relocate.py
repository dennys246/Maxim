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
from maxim.devices import _read
from maxim.exceptions import (
    DeviceConfigRefused,
    DeviceIdentityDivergence,
    DeviceLocalRefused,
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
    tree = ast.parse(textwrap.dedent(inspect.getsource(_read.read_candidates)))
    (fn,) = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    return fn


def test_the_per_address_handler_records_only_a_class_name() -> None:
    """The shared reader (``devices/_read.py::read_candidates``, relocate's and the host-less add's, review AR-1)."""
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
        (
            "except DeviceConnectRefused as e:",
            "except DeviceConnectRefused as e:  # noqa\n            logger.info(str(e))",
        ),
    ],
)
def test_the_handler_guard_sees_a_mutation(mutation, monkeypatch) -> None:
    """Deletion probe: each mutation of the shipped shape turns the guard red."""
    old, new = mutation
    source = textwrap.dedent(inspect.getsource(_read.read_candidates))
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


# ── review folds (WI-2, EX-5, AR-7) ─────────────────────────────────────────────────────────────────────────────


def _proxied(monkeypatch, *addresses: str) -> None:
    def refusal(address: str):
        return DeviceLocalRefused(f"proxy for {address}") if address in addresses else None

    monkeypatch.setattr(identity, "proxy_refusal", refusal)


def test_a_proxy_at_the_current_address_propagates_without_browsing(home, net, monkeypatch) -> None:
    """WI-2: a local setting every candidate would hit too is said, not mistaken for "the robot moved"."""
    net["answers"][OLD] = _outcome(OLD)  # the daemon answers; the proxy rule is what refuses
    _proxied(monkeypatch, OLD)
    with pytest.raises(DeviceConfigRefused):
        devices.relocate("rosie", confirm=_never)
    assert net["discovered"] == 0


def test_every_candidate_refused_by_a_local_setting_is_a_config_refusal(home, net, monkeypatch) -> None:
    net["answers"][NEW] = _outcome(NEW)
    net["answers"]["192.168.1.21"] = _outcome("192.168.1.21")
    net["report"] = DiscoveryReport(devices=(_device(NEW), _device("192.168.1.21")))
    _proxied(monkeypatch, NEW, "192.168.1.21")  # OLD does not answer: unreachable, so relocate browses
    with pytest.raises(DeviceLocalRefused) as info:
        devices.relocate("rosie", confirm=_never)
    assert (
        type(info.value) is DeviceLocalRefused and "NO_PROXY" in info.value.fix_hint and info.value.__context__ is None
    )
    assert net["discovered"] == 1 and {NEW, "192.168.1.21"} <= set(net["probed"])


def test_only_true_confirms(home, net) -> None:
    """EX-5: a truthy non-``True`` answer (a string a caller forgot to parse) declines."""
    net["answers"][NEW] = _outcome(NEW)
    net["report"] = DiscoveryReport(devices=(_device(NEW),))
    before = (home / "robots.yaml").read_text()
    with pytest.raises(DeviceRelocateDeclined):
        devices.relocate("rosie", confirm=lambda _c: "yes")  # type: ignore[arg-type,return-value]
    assert (home / "robots.yaml").read_text() == before


@pytest.mark.parametrize("kwargs", [{"discover_timeout": float("nan")}, {"timeout": -1.0}, {"discover_timeout": 0}])
def test_bad_timeouts_refuse_before_any_probe(home, net, kwargs) -> None:
    """AR-7/EX-9: both timeouts are validated before the current address is dialled."""
    with pytest.raises(ValueError):
        devices.relocate("rosie", confirm=_never, **kwargs)
    assert net["probed"] == [] and net["discovered"] == 0


# ── delta round 1 folds (DX-1/DW-1, DX-2) ───────────────────────────────────────────────────────────────────────


def test_another_robot_on_another_sdk_at_the_old_address_still_browses(home, net) -> None:
    """DX-1/DW-1: DHCP gave the old address to another robot whose daemon is a different minor. That version
    refusal depends on whoever answers there, so relocate browses and finds the pinned robot; no daemon text."""
    net["answers"][OLD] = _outcome(OLD, hardware_id=OTHER, version=f"1.9.0-{PLANTED}", era="minor_drift")
    net["answers"][NEW] = _outcome(NEW)
    net["report"] = DiscoveryReport(devices=(_device(NEW, claimed=PIN),))
    entry = devices.relocate("rosie", confirm=lambda _c: True)
    assert entry.host == NEW and net["discovered"] == 1


def test_no_local_sdk_at_the_current_address_refuses_without_browsing(home, net) -> None:
    net["answers"][OLD] = _outcome(OLD, era="sdk_missing")
    with pytest.raises(DeviceLocalRefused):
        devices.relocate("rosie", confirm=_never)
    assert net["discovered"] == 0


def test_version_mismatches_everywhere_are_a_config_verdict_not_dhcp(home, net) -> None:
    """DX-1/EX2-1: a version refusal is that daemon's, so it never earns the NO_PROXY verdict; but it is raised
    before the id is compared, so the pinned robot may be the one answering: never "check DHCP" either."""
    net["answers"][NEW] = _outcome(NEW, version="1.9.0", era="minor_drift")
    net["report"] = DiscoveryReport(devices=(_device(NEW),))
    with pytest.raises(DeviceConfigRefused) as info:
        devices.relocate("rosie", confirm=_never)
    assert type(info.value) is DeviceConfigRefused and f"{NEW} (DeviceConfigRefused)" in str(info.value)
    assert "1.9.0" not in str(info.value) and "NO_PROXY" not in info.value.fix_hint
    assert info.value.fix_hint.index("maxim device check rosie") < info.value.fix_hint.index("DHCP")


def test_a_drifted_robot_that_never_moved_is_not_told_to_check_dhcp(home, net) -> None:
    """EX2-1: rosie is still at OLD, on a daemon minor the local SDK does not match."""
    net["answers"][OLD] = _outcome(OLD, version="1.9.0", era="minor_drift")
    net["report"] = DiscoveryReport(devices=(_device(OLD, claimed=PIN),))
    with pytest.raises(DeviceConfigRefused) as info:
        devices.relocate("rosie", confirm=_never)
    assert net["discovered"] == 1 and "may not have moved" in info.value.fix_hint


def test_a_local_and_a_version_refusal_together_are_a_config_verdict(home, net, monkeypatch) -> None:
    net["answers"][NEW] = _outcome(NEW)
    net["answers"]["192.168.1.21"] = _outcome("192.168.1.21", version="1.9.0", era="minor_drift")
    net["report"] = DiscoveryReport(devices=(_device(NEW), _device("192.168.1.21")))
    _proxied(monkeypatch, NEW)
    with pytest.raises(DeviceConfigRefused) as info:
        devices.relocate("rosie", confirm=_never)
    assert type(info.value) is DeviceConfigRefused


def test_one_proxied_candidate_and_another_robot_is_not_a_local_setting(home, net, monkeypatch) -> None:
    """DX-2: the local verdict needs EVERY read refused locally and no other robot answering. EX4-1: the proxied
    daemon may be rosie (the proxy rule runs before the id is compared), so it is the config verdict, never DHCP."""
    net["answers"][NEW] = _outcome(NEW)
    net["answers"]["192.168.1.21"] = _outcome("192.168.1.21", hardware_id=OTHER)
    net["report"] = DiscoveryReport(devices=(_device(NEW), _device("192.168.1.21")))
    _proxied(monkeypatch, NEW)
    with pytest.raises(DeviceConfigRefused) as info:
        devices.relocate("rosie", confirm=_never)
    assert type(info.value) is DeviceConfigRefused and "may not have moved" in info.value.fix_hint


def test_one_proxied_candidate_and_one_unreachable_is_not_a_local_setting(home, net, monkeypatch) -> None:
    net["answers"][NEW] = _outcome(NEW)
    net["report"] = DiscoveryReport(devices=(_device(NEW), _device("192.168.1.21")))
    _proxied(monkeypatch, NEW)
    with pytest.raises(DeviceConfigRefused) as info:  # EX4-1: not local, and never DHCP
        devices.relocate("rosie", confirm=_never)
    assert type(info.value) is DeviceConfigRefused


# ── delta round 3 folds (EX3-1/DA3-1, EX3-2) ────────────────────────────────────────────────────────────────────


def test_a_drifted_robot_at_its_old_address_and_not_advertised_is_not_told_dhcp(home, net) -> None:
    """EX3-1: step 2's version refusal counts toward the verdict even when the browse finds nothing."""
    net["answers"][OLD] = _outcome(OLD, version="1.9.0", era="minor_drift")
    with pytest.raises(DeviceConfigRefused) as info:
        devices.relocate("rosie", confirm=_never)
    assert type(info.value) is DeviceConfigRefused and f"{OLD} (DeviceConfigRefused)" in str(info.value)
    assert "may not have moved" in info.value.fix_hint and "1.9.0" not in str(info.value)


@pytest.mark.parametrize("other", ["unreachable", "another robot"])
def test_a_version_refusal_beside_other_outcomes_is_still_the_config_verdict(home, net, other) -> None:
    """EX3-1 P4/P7, DA3-1: a version refusal ANYWHERE may hide the pin, whatever else answered."""
    net["answers"][NEW] = _outcome(NEW, version="1.9.0", era="minor_drift")
    if other == "another robot":
        net["answers"]["192.168.1.21"] = _outcome("192.168.1.21", hardware_id=OTHER)
    net["report"] = DiscoveryReport(devices=(_device(NEW), _device("192.168.1.21")))
    with pytest.raises(DeviceConfigRefused) as info:
        devices.relocate("rosie", confirm=_never)
    assert type(info.value) is DeviceConfigRefused


@pytest.mark.parametrize(
    "over", [{"era": "sdk_missing", "sdk_version": None}, {"era": "era_mismatch", "sdk_version": (1, 4)}]
)
def test_a_local_sdk_refusal_at_the_current_address_carries_no_daemon_text(home, net, capsys, over) -> None:
    """EX3-2: raised again from literals only; the original names the daemon's version (``==<version>``)."""
    net["answers"][OLD] = _outcome(OLD, version=f"1.9.0-{PLANTED}", **over)
    with pytest.raises(DeviceLocalRefused) as info:
        devices.relocate("rosie", confirm=_never)
    text = f"{info.value} {info.value.fix_hint}"
    assert PLANTED not in text and OLD in str(info.value) and net["discovered"] == 0
    assert "maxim device check rosie" in info.value.fix_hint  # EX4-6
    assert info.value.__context__ is None and info.value.__cause__ is None
    assert run_device_subcommand(["relocate", "rosie", "--yes"]) == 2
    assert PLANTED not in capsys.readouterr().err


def test_every_candidate_local_after_an_unreachable_old_address_is_local(home, net, monkeypatch) -> None:
    """The local verdict reads the candidates: an old address that merely did not answer does not cancel it."""
    net["answers"][NEW] = _outcome(NEW)
    net["report"] = DiscoveryReport(devices=(_device(NEW),))
    _proxied(monkeypatch, NEW)
    with pytest.raises(DeviceLocalRefused):
        devices.relocate("rosie", confirm=_never)


def test_a_robot_that_missed_step_2_while_booting_is_found_at_its_old_address(home, net, monkeypatch) -> None:
    """R5-2: the discovered old address is read again, so one failed read at step 2 is not "check DHCP"."""
    reads = {"n": 0}
    real = reachy_probe.probe_daemon

    def booting(target, **kw):
        if target == OLD:
            reads["n"] += 1
            if reads["n"] == 1:
                return reachy_probe.ProbeOutcome(target=target, failure="tcp", error="booting")
        return real(target, **kw)

    net["answers"][OLD] = _outcome(OLD)
    net["report"] = DiscoveryReport(devices=(_device(OLD, claimed=PIN),))
    monkeypatch.setattr(reachy_probe, "probe_daemon", booting)
    assert devices.relocate("rosie", confirm=_never).host == OLD


def test_a_non_version_refusal_at_the_old_address_beside_local_candidates_is_not_every_address(home, net, monkeypatch):
    """R5-1: the old address (unreported id) and a proxied candidate: not "a local setting refused every address"."""
    net["answers"][OLD] = _outcome(OLD, hardware_id=None)
    net["answers"][NEW] = _outcome(NEW)
    net["report"] = DiscoveryReport(devices=(_device(OLD), _device(NEW)))
    _proxied(monkeypatch, NEW)
    with pytest.raises(DeviceConfigRefused) as info:
        devices.relocate("rosie", confirm=_never)
    assert type(info.value) is DeviceConfigRefused and "every" not in str(info.value)
