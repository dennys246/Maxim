"""#1806 PR 3 (approach note §3d): ``maxim.devices.discover`` and the ``Advertised`` type (owner D31, D35, D37).

The browse is bounded while it runs, keeps only private addresses, never dials the advertised port, and hands back
advertised text only as :class:`Advertised`, which formats as ``<advertised>`` everywhere. Every network seam is
faked; a socket spy asserts the browse itself opens no TCP connection.
"""

from __future__ import annotations

import copy
import dataclasses
import inspect
import io
import json
import logging
import pickle
import socket
import subprocess
from types import SimpleNamespace
from typing import Any

import pytest

from maxim import _offline
from maxim.exceptions import DiscoveryUnavailable
from maxim.hardware.reachy import discovery
from maxim.hardware.reachy.discovery import (
    Advertised,
    DiscoveredDevice,
    DiscoveryReport,
    RelocateContext,
    _Browse,
    _Raw,
    build_report,
)

PLANTED = "PLANTED-advertised-text-7f3a"
PIN = "0123456789abcdef"


# ── the red gate: advertised text never formats as itself (D37) ──────────────────────────────────────────────────


def _rendered(value: Any) -> dict[str, str]:
    """``value`` through every formatting route a log line, an exception or a prompt template could take."""
    records: list[str] = []

    class _Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(self.format(record))

    log = logging.getLogger("test_1806_pr3.red_gate")
    handler = _Capture()
    log.addHandler(handler)
    log.propagate = False
    try:
        log.warning("value %s / %r", value, value)
    finally:
        log.removeHandler(handler)
    out = {
        "str": str(value),
        "fstring": f"{value} {value!r}",
        "percent": "%s %r" % (value, value),  # noqa: UP031 -- the % route is what is tested
        "format": "{} {!r}".format(value, value),  # noqa: UP032 -- the str.format route is what is tested
        "repr": repr(value),
        "json_default_str": json.dumps(value, default=str),
        "logging": "\n".join(records),
    }
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        out["asdict"] = str(dataclasses.asdict(value))
    if isinstance(value, Advertised):
        out["format_spec"] = f"{value:>30} {value:s}"
        out["getmembers"] = str(inspect.getmembers(value))
        out["dir_dump"] = str({k: getattr(value, k) for k in dir(value)})
    return out


def _leaks(value: Any) -> list[str]:
    return [route for route, text in _rendered(value).items() if PLANTED in text]


def _planted_report() -> tuple[DiscoveryReport, RelocateContext]:
    adv = Advertised(PLANTED)
    device = DiscoveredDevice(
        instance=adv, host=Advertised(PLANTED), robot_name=Advertised(PLANTED), version=Advertised(PLANTED),
        model=Advertised(PLANTED), addresses=("192.168.1.20",), reachable=("192.168.1.20",),
    )  # fmt: skip
    return DiscoveryReport(devices=(device,)), RelocateContext(name="rosie", pin=PIN, advertised_name=adv)


def test_red_gate_no_route_formats_the_planted_text() -> None:
    report, context = _planted_report()
    device = report.devices[0]
    values: list[Any] = [report, context, device]
    values += [
        getattr(device, f.name) for f in dataclasses.fields(device) if isinstance(getattr(device, f.name), Advertised)
    ]
    assert len(values) == 8  # report, context, device and its five Advertised fields
    for value in values:
        assert _leaks(value) == [], type(value).__name__
    assert PLANTED not in " ".join(context.lines())


def test_red_gate_deletion_probe_a_plain_str_leaks() -> None:
    """The probe: the same routes over a plain ``str`` field leak, so the empty result above is real."""
    assert set(_leaks(PLANTED)) >= {"str", "fstring", "percent", "format", "repr", "json_default_str", "logging"}
    plain = dataclasses.replace(_planted_report()[1], name=PLANTED)
    assert "asdict" in _leaks(plain)


def test_red_gate_serialisers_and_concatenation_raise() -> None:
    adv = Advertised(PLANTED)
    for attempt in (
        lambda: pickle.dumps(adv),
        lambda: pickle.dumps(_planted_report()[0]),
        lambda: json.dumps(adv),
        lambda: ",".join([adv]),  # type: ignore[list-item]
        lambda: "x" + adv,  # type: ignore[operator]
        lambda: adv.__init__("other"),  # type: ignore[misc]
        lambda: type("Sub", (Advertised,), {}),
    ):
        with pytest.raises(TypeError):
            attempt()
    with pytest.raises(AttributeError):
        adv.anything = 1  # type: ignore[attr-defined]
    with pytest.raises(AttributeError):
        del adv.anything  # type: ignore[attr-defined]
    assert adv.reveal_advertised_text() == PLANTED  # the second __init__ changed nothing


def test_advertised_identity_and_equality() -> None:
    adv = Advertised(PLANTED)
    assert not isinstance(adv, (str, bytes))
    assert (adv == PLANTED) is False and (adv != PLANTED) is True
    assert adv == Advertised(PLANTED) and hash(adv) == hash(Advertised(PLANTED))
    assert copy.copy(adv) is adv and copy.deepcopy(adv) is adv
    assert "_Advertised__text" not in vars(Advertised)  # the slot descriptor is hidden (D3d8-1)
    with pytest.raises(TypeError):
        sorted([adv, Advertised("b")])  # type: ignore[type-var]
    with pytest.raises(TypeError):
        Advertised(b"bytes")  # type: ignore[arg-type]


# ── step 1: latch first, then the timeout ────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("bad", [0, -1, 30.5, float("nan"), float("inf"), True, "5"])
def test_bad_timeouts_are_refused(bad: Any) -> None:
    with pytest.raises(ValueError):
        discovery.validate_timeout(bad)


def test_offline_is_refused_before_anything_starts(monkeypatch: pytest.MonkeyPatch) -> None:
    from maxim import devices

    monkeypatch.setattr(_offline, "is_offline", lambda: True)
    monkeypatch.setattr(subprocess, "Popen", _forbidden("Popen"))
    before = len(_offline.ledger())
    with pytest.raises(DiscoveryUnavailable) as info:
        devices.discover(float("nan"))  # the latch comes before the timeout check
    assert isinstance(info.value.__cause__, _offline.OfflineRefusal)
    assert len(_offline.ledger()) == before + 1  # booked: a census site


def test_offline_engaged_mid_browse_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """The recheck after the browse (D3d2-6: zeroconf logs and swallows a refused send)."""
    state = {"offline": False}
    monkeypatch.setattr(_offline, "is_offline", lambda: state["offline"])

    def browse(timeout: float) -> _Browse:
        state["offline"] = True
        return _Browse()

    monkeypatch.setattr(discovery, "_browse", browse)
    with pytest.raises(DiscoveryUnavailable) as info:
        discovery.discover(1.0, pins={})
    assert isinstance(info.value.__cause__, _offline.OfflineRefusal)


def test_an_offline_refusal_inside_the_browse_is_chained(monkeypatch: pytest.MonkeyPatch) -> None:
    def browse(timeout: float) -> _Browse:
        raise _offline.OfflineRefusal("offline (test): subprocess.Popen refused")

    monkeypatch.setattr(discovery, "_browse", browse)
    with pytest.raises(DiscoveryUnavailable) as info:
        discovery.discover(1.0, pins={})
    assert isinstance(info.value.__cause__, _offline.OfflineRefusal)


# ── step 2: the bounded browse (behavioural guard, D3d-6 / D3d2-5) ───────────────────────────────────────────────


def _forbidden(what: str) -> Any:
    def refuse(*_a: Any, **_k: Any) -> Any:
        raise AssertionError(f"{what} must not be called here")

    return refuse


@pytest.fixture
def socket_spy(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    connects: list[Any] = []

    def spy_connect(self: socket.socket, address: Any) -> None:
        connects.append(address)
        raise OSError("socket spy: no connect allowed in the browse")

    def spy_create(address: Any, *_a: Any, **_k: Any) -> Any:
        connects.append(address)
        raise OSError("socket spy: no connect allowed in the browse")

    monkeypatch.setattr(socket.socket, "connect", spy_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", spy_connect)
    monkeypatch.setattr(socket, "create_connection", spy_create)
    return connects


class _FakeProc:
    def __init__(self, argv: list[str], output: bytes) -> None:
        self.argv = argv
        self.stdout = io.BytesIO(output)
        self.stderr = io.BytesIO(b"")
        self.terminated = False

    def terminate(self) -> None:
        self.terminated = True

    def kill(self) -> None:
        self.terminated = True

    def wait(self, timeout: float | None = None) -> int:
        return 0


def _browse_lines(names: list[str]) -> bytes:
    head = b"Browsing for _reachy-mini._tcp\nTimestamp     A/R  Flags  if Domain  Service Type  Instance Name\n"
    rows = b"".join(f"12:00:00.000  Add  2  4 local.  _reachy-mini._tcp.  {n}\n".encode() for n in names)
    return head + rows


def _resolve_lines(name: str, txt: str) -> bytes:
    return f"{name}._reachy-mini._tcp.local. can be reached at {name}.local.:8000\n {txt}\n".encode()


def _sdk() -> Any:
    pytest.importorskip("reachy_mini")
    from reachy_mini.utils import discovery as sdk_discovery

    return sdk_discovery


def test_sdk_helper_signatures_are_pinned() -> None:
    """The private SDK helper this module calls, and the zeroconf API it uses, keep their shape (D3d-6; D21's pin)."""
    sdk = _sdk()
    assert list(inspect.signature(sdk._dnssd_resolve).parameters) == ["name", "service_type"]
    assert sdk.SERVICE_TYPE == discovery.ZEROCONF_SERVICE_TYPE
    zeroconf = pytest.importorskip("zeroconf")
    assert "timeout" in inspect.signature(zeroconf.Zeroconf.get_service_info).parameters
    assert "listener" in inspect.signature(zeroconf.ServiceBrowser.__init__).parameters
    assert "version" in inspect.signature(zeroconf.ServiceInfo.parsed_addresses).parameters
    assert {"Error", "IPVersion", "ServiceBrowser", "Zeroconf"} <= set(dir(zeroconf))


def test_darwin_browse_caps_a_flood_and_never_connects(monkeypatch: pytest.MonkeyPatch, socket_spy: list[Any]) -> None:
    sdk = _sdk()
    names = [f"robot-{i}" for i in range(40)]
    spawned: list[list[str]] = []

    def fake_popen(argv: list[str], **kwargs: Any) -> _FakeProc:
        spawned.append(argv)
        if argv[1] == "-B":
            assert kwargs.get("env") is not None, "Maxim's own dns-sd -B child runs with child_env()"
            return _FakeProc(argv, _browse_lines(names + names))  # duplicates are not new names
        return _FakeProc(argv, _resolve_lines(argv[2], f"address=192.168.1.{len(spawned)} unit_id={PIN}"))

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    monkeypatch.setattr(sdk.time, "sleep", lambda _s: None)
    monkeypatch.setattr(discovery.sys, "platform", "darwin")
    found = discovery._browse(0.05)
    assert socket_spy == []
    assert len(found.records) == discovery.MAX_NAMES
    assert found.dropped > 0  # the names past the cap and the lines past the cap, counted
    assert [argv[1] for argv in spawned].count("-L") == discovery.MAX_NAMES
    assert found.records[0].properties["address"].startswith("192.168.1.")


def test_darwin_deadline_counts_the_unresolved(monkeypatch: pytest.MonkeyPatch) -> None:
    sdk = _sdk()
    monkeypatch.setattr(sdk, "_dnssd_resolve", _forbidden("a resolve past the deadline"))
    monkeypatch.setattr(discovery, "_browse_dnssd_names", lambda _t: (["a", "b", "c"], 0))
    found = discovery._browse_dnssd(0.01, deadline=0.0)
    assert found.records == [] and found.unresolved == 3


class _FakeInfo:
    def __init__(self, name: str) -> None:
        self.server = f"{name}.local."
        self.port = 8000
        self.properties = {b"address": b"192.168.1.30", b"robot_name": PLANTED.encode(), b"caps": b"x", b"k": None}

    def parsed_addresses(self, version: Any = None) -> list[str]:
        return ["192.168.1.30", "8.8.8.8"]


def _fake_zeroconf(names: list[str], resolved: set[str]) -> Any:
    class Error(Exception):
        pass

    class Zeroconf:
        closed = False

        def get_service_info(self, type_: str, name: str, timeout: int = 3000) -> Any:
            assert timeout == discovery.RESOLVE_TIMEOUT_MS
            return _FakeInfo(name) if name in resolved else None

        def close(self) -> None:
            Zeroconf.closed = True

    class ServiceBrowser:
        def __init__(self, zc: Any, type_: str, listener: Any) -> None:
            for name in names:  # a PTR flood arrives on the browser thread; the listener only records it
                listener.add_service(zc, type_, name)

        def cancel(self) -> None:
            return None

    return SimpleNamespace(
        Zeroconf=Zeroconf, ServiceBrowser=ServiceBrowser, Error=Error, IPVersion=SimpleNamespace(V4Only=4)
    )


def test_zeroconf_browse_caps_a_flood_and_never_connects(
    monkeypatch: pytest.MonkeyPatch, socket_spy: list[Any]
) -> None:
    from maxim.utils import optional_deps

    full = [f"r{i}.{discovery.ZEROCONF_SERVICE_TYPE}" for i in range(30)]
    fake = _fake_zeroconf(full, resolved=set(full[:10]))
    monkeypatch.setattr(optional_deps, "require_optional_dependency", lambda name, **_k: fake)
    monkeypatch.setattr(discovery.time, "sleep", lambda _s: None)
    monkeypatch.setattr(discovery.sys, "platform", "linux")
    found = discovery._browse(0.05)
    assert socket_spy == []
    assert fake.Zeroconf.closed
    assert len(found.records) == 10 and found.unresolved == discovery.MAX_NAMES - 10 and found.dropped == 14
    assert found.records[0].name == "r0" and set(found.records[0].properties) == {"address", "robot_name"}


def test_zeroconf_errors_become_discovery_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    from maxim.utils import optional_deps

    fake = _fake_zeroconf([], set())

    def broken() -> Any:
        raise OSError(48, "Address already in use")

    fake.Zeroconf = broken
    monkeypatch.setattr(optional_deps, "require_optional_dependency", lambda name, **_k: fake)
    with pytest.raises(DiscoveryUnavailable) as info:
        discovery._browse_zeroconf(0.01, deadline=1e12)
    assert isinstance(info.value.__cause__, OSError)


def test_a_long_dnssd_line_is_read_in_bounded_pieces() -> None:
    recorder = discovery._NameRecorder()
    discovery._read_dnssd_lines(io.BytesIO(b"x" * 100_000 + b"\n"), recorder)
    assert recorder.snapshot() == ([], 0)


# ── steps 3–5: sanitise, filter, liveness, labels ────────────────────────────────────────────────────────────────


def _raw(name: str, addresses: list[str], **props: str) -> _Raw:
    return _Raw(name=name, host=f"{name}.local.", port=8000, addresses=addresses, properties=props)


def test_only_private_hygienic_addresses_are_kept_and_counted() -> None:
    dials: list[tuple[str, int]] = []

    def dial(address: str, port: int, *, timeout: float) -> str | None:
        dials.append((address, port))
        return None if address.endswith(".20") else "connection refused"

    raw = _raw(
        "a",
        ["192.168.1.20", "8.8.8.8", "127.0.0.1", "169.254.1.1", "100.64.0.9", "10.0.0.5", "172.16.0.1", "192.168.1.21"],
    )
    report = build_report(_Browse(records=[raw]), pins={}, dial=dial)
    device = report.devices[0]
    assert device.addresses == ("192.168.1.20", "100.64.0.9", "10.0.0.5", "172.16.0.1")
    assert report.dropped_addresses == 4  # public, loopback, link-local, and one over the per-record cap
    assert device.reachable == ("192.168.1.20",)
    assert {port for _, port in dials} == {8000}  # the daemon port, never the advertised one
    assert report.truncated


def test_a_txt_address_replaces_the_a_records() -> None:
    report = build_report(
        _Browse(records=[_raw("a", ["192.168.1.40"], address="10.1.1.1")]), pins={}, dial=lambda *a, **k: None
    )
    assert report.devices[0].addresses == ("10.1.1.1",)


def test_dials_are_capped_and_the_rest_counted_unchecked() -> None:
    records = [_raw(f"r{i}", [f"192.168.{i}.1", f"192.168.{i}.2"]) for i in range(10)]
    report = build_report(_Browse(records=records), pins={}, dial=lambda *a, **k: None)
    assert sum(len(d.reachable) for d in report.devices) == discovery.MAX_DIALS
    assert report.unchecked_addresses == 20 - discovery.MAX_DIALS and report.truncated


def test_claims_ids_labels_and_duplicates() -> None:
    records = [
        _raw("a", ["192.168.1.2"], unit_id=PIN, robot_name="twin", version="1.8.3"),
        _raw("b", ["192.168.1.3"], unit_id="NOT-HEX", robot_name="twin"),
        _raw("c", ["192.168.1.4"], unit_id=PIN.upper()),
    ]
    report = build_report(_Browse(records=records), pins={PIN: "rosie"}, dial=lambda *a, **k: None)
    a, b, c = report.devices
    assert (a.claimed_id, a.entry) == (PIN, "rosie")
    assert b.claimed_id is None and c.claimed_id is None  # only 16 lowercase hex is a claim
    assert a.duplicate_name and b.duplicate_name and not c.duplicate_name
    assert a.advertised_port == 8000 and not report.truncated
    assert isinstance(a.robot_name, Advertised) and a.robot_name.reveal_advertised_text() == "twin"


def test_txt_values_are_sanitised_at_ingest() -> None:
    raw = _raw("evil\x1b]8;;http://x\x07name", ["192.168.1.2"], robot_name="‮red\x1b[31m" + "x" * 500)
    device = build_report(_Browse(records=[raw]), pins={}, dial=lambda *a, **k: None).devices[0]
    name = device.robot_name.reveal_advertised_text() if device.robot_name else ""
    instance = device.instance.reveal_advertised_text() if device.instance else ""
    assert "\x1b" not in name + instance and "‮" not in name and len(name) <= 128


def test_report_counts_are_numbers_only() -> None:
    report = DiscoveryReport(dropped_records=2, unresolved_records=1)
    assert report.truncated and report.counts() == (
        "dropped records 2, unresolved records 1, dropped addresses 0, unchecked addresses 0"
    )
    with pytest.raises(ValueError):
        DiscoveryReport(extra={"devices": ()})


def test_discover_labels_registered_pins(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    from maxim import devices
    from maxim.utils.paths import _reset_caches

    monkeypatch.setenv("MAXIM_DATA_HOME", str(tmp_path))
    _reset_caches()
    (tmp_path / "robots.yaml").write_text(
        f'robots:\n  rosie:\n    type: reachy_mini\n    hardware_id: "{PIN}"\n    config: {{host: 192.168.1.9}}\n'
    )
    monkeypatch.setattr(discovery, "_browse", lambda t: _Browse(records=[_raw("a", ["192.168.1.2"], unit_id=PIN)]))
    monkeypatch.setattr("maxim.hardware.reachy.probe.tcp_connect_error", lambda *a, **k: None)
    try:
        report = devices.discover(1.0)
    finally:
        _reset_caches()
    assert report.devices[0].entry == "rosie" and report.devices[0].reachable == ("192.168.1.2",)
