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


@pytest.mark.extras_reachy  # the real SDK (#1980): runs in the R2 reachy cells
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


@pytest.mark.extras_reachy  # the real SDK (#1980): runs in the R2 reachy cells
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


@pytest.mark.extras_reachy  # the real SDK (#1980): runs in the R2 reachy cells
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


# ── review folds (Executor EX-1..EX-7, Wire WI-1, Architecture AR-4/AR-9) ───────────────────────────────────────


def _zc_with(listed: list[str], *, on_browse: Any = None, info_for: Any = None) -> Any:
    class Error(Exception):
        pass

    class BadTypeInNameException(Error):
        pass

    calls: list[str] = []

    class Zeroconf:
        def get_service_info(self, type_: str, name: str, timeout: int = 3000) -> Any:
            calls.append(name)
            return info_for(name, BadTypeInNameException) if info_for else None

        def close(self) -> None:
            return None

    class ServiceBrowser:
        def __init__(self, zc: Any, type_: str, listener: Any) -> None:
            for name in listed:
                listener.add_service(zc, type_, name)
            if on_browse:
                on_browse()

        def cancel(self) -> None:
            return None

    return SimpleNamespace(
        Zeroconf=Zeroconf, ServiceBrowser=ServiceBrowser, Error=Error,
        BadTypeInNameException=BadTypeInNameException, IPVersion=SimpleNamespace(V4Only=4), calls=calls,
    )  # fmt: skip


@pytest.fixture
def linux(monkeypatch: pytest.MonkeyPatch) -> Any:
    from maxim.utils import optional_deps

    holder: dict[str, Any] = {}
    monkeypatch.setattr(optional_deps, "require_optional_dependency", lambda name, **_k: holder["zc"])
    monkeypatch.setattr(discovery.time, "sleep", lambda _s: None)
    return holder


def test_zeroconf_a_spoofed_alias_is_dropped_and_a_bad_name_is_unresolved(linux: Any) -> None:
    """EX-1: a PTR alias outside the type is dropped before any resolve; a malformed name costs one unresolved."""
    good = f"robot.{discovery.ZEROCONF_SERVICE_TYPE}"
    bad = f"bad.{discovery.ZEROCONF_SERVICE_TYPE}"

    def info_for(name: str, bad_type: Any) -> Any:
        if name == bad:
            raise bad_type(name)
        return _FakeInfo(name)

    bare, empty = discovery.ZEROCONF_SERVICE_TYPE, "." + discovery.ZEROCONF_SERVICE_TYPE
    linux["zc"] = _zc_with([good, "x.y._other._tcp.local.", bare, empty, bad], info_for=info_for)
    found = discovery._browse_zeroconf(0.01, deadline=1e12)
    assert [r.name for r in found.records] == ["robot"]
    assert (found.dropped, found.unresolved) == (3, 1)
    assert not {bare, empty} & set(linux["zc"].calls)
    assert "x.y._other._tcp.local." not in linux["zc"].calls


def test_zeroconf_deadline_counts_every_name_unresolved(linux: Any) -> None:
    names = [f"r{i}.{discovery.ZEROCONF_SERVICE_TYPE}" for i in range(5)]
    linux["zc"] = _zc_with(names, info_for=lambda n, _b: _FakeInfo(n))
    found = discovery._browse_zeroconf(0.01, deadline=0.0)
    assert found.unresolved == 5 and found.records == [] and linux["zc"].calls == []


def test_zeroconf_offline_after_the_browse_resolves_nothing(linux: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """EX-3: the recheck after the browse (D3d2-6), inside the real browse path."""
    state = {"offline": False}
    monkeypatch.setattr(_offline, "is_offline", lambda: state["offline"])
    linux["zc"] = _zc_with(
        [f"r.{discovery.ZEROCONF_SERVICE_TYPE}"],
        on_browse=lambda: state.update(offline=True),
        info_for=lambda n, _b: _FakeInfo(n),
    )
    with pytest.raises(DiscoveryUnavailable) as info:
        discovery._browse_zeroconf(0.01, deadline=1e12)
    assert isinstance(info.value.__cause__, _offline.OfflineRefusal) and linux["zc"].calls == []


def test_a_missing_extra_is_discovery_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    """WI-1: a base install refuses with the install hint, never an ImportError traceback."""
    from maxim.utils import optional_deps

    def missing(name: str, **_k: Any) -> Any:
        raise optional_deps.OptionalDependencyError(name)

    monkeypatch.setattr(optional_deps, "require_optional_dependency", missing)
    for browse in (discovery._browse_zeroconf, discovery._browse_dnssd):
        with pytest.raises(DiscoveryUnavailable) as info:
            browse(0.01, 1e12)
        assert isinstance(info.value.__cause__, optional_deps.OptionalDependencyError)
        assert "pip install" in info.value.fix_hint


@pytest.fixture
def darwin(monkeypatch: pytest.MonkeyPatch) -> Any:
    sdk = _sdk()
    monkeypatch.setattr(sdk.time, "sleep", lambda _s: None)
    return sdk


@pytest.mark.extras_reachy  # the real SDK (#1980): runs in the R2 reachy cells
@pytest.mark.parametrize("error", [UnicodeError("label empty or too long"), OSError("dns-sd -L failed")])
def test_dnssd_unresolved_and_resolve_errors_are_counted(
    darwin: Any, monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    """EX-2/EX-4 (DX-4): a resolve that returns nothing, or raises (UnicodeError on an over-long host, an OSError),
    is one unresolved."""

    def resolve(name: str, service_type: str) -> Any:
        if name == "long":
            raise error
        return None

    monkeypatch.setattr(darwin, "_dnssd_resolve", resolve)
    monkeypatch.setattr(discovery, "_browse_dnssd_names", lambda _t: (["none", "long"], 0))
    found = discovery._browse_dnssd(0.01, deadline=1e12)
    assert found.unresolved == 2 and found.records == []


@pytest.mark.extras_reachy  # the real SDK (#1980): runs in the R2 reachy cells
def test_dnssd_offline_refusal_from_a_resolve_propagates(darwin: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    def resolve(name: str, service_type: str) -> Any:
        raise _offline.OfflineRefusal("offline (test): subprocess.Popen refused")

    monkeypatch.setattr(darwin, "_dnssd_resolve", resolve)
    monkeypatch.setattr(discovery, "_browse_dnssd_names", lambda _t: (["a"], 0))
    with pytest.raises(_offline.OfflineRefusal):
        discovery._browse_dnssd(0.01, deadline=1e12)


@pytest.mark.extras_reachy  # the real SDK (#1980): runs in the R2 reachy cells
def test_dnssd_a_renamed_sdk_helper_is_discovery_unavailable(darwin: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delattr(darwin, "_dnssd_resolve")
    with pytest.raises(DiscoveryUnavailable):
        discovery._browse_dnssd(0.01, deadline=1e12)


@pytest.mark.extras_reachy  # the real SDK (#1980): runs in the R2 reachy cells
def test_dnssd_offline_after_the_browse_resolves_nothing(darwin: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """EX-3: the darwin recheck after the browse."""
    state = {"offline": False}
    monkeypatch.setattr(_offline, "is_offline", lambda: state["offline"])
    monkeypatch.setattr(darwin, "_dnssd_resolve", _forbidden("a resolve after the latch went up"))

    def names(_t: float) -> tuple[list[str], int]:
        state["offline"] = True
        return ["a"], 0

    monkeypatch.setattr(discovery, "_browse_dnssd_names", names)
    with pytest.raises(DiscoveryUnavailable) as info:
        discovery._browse_dnssd(0.01, deadline=1e12)
    assert isinstance(info.value.__cause__, _offline.OfflineRefusal)


def test_an_add_line_past_the_line_cap_is_counted() -> None:
    """EX-4: 64 parsed lines (two header lines + 62 rows), then a new "Add" line: it may hold a name, so it is
    counted as dropped."""
    recorder = discovery._NameRecorder()
    lines = _browse_lines(["same"] * (discovery.MAX_BROWSE_LINES - 2) + ["late"])
    discovery._read_dnssd_lines(io.BytesIO(lines), recorder)
    assert recorder.snapshot() == (["same"], 1)


def test_the_dns_sd_pipe_is_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    """EX-6: the browse child's stdout is closed, not left to the garbage collector."""
    procs: list[_FakeProc] = []

    def fake_popen(argv: list[str], **_k: Any) -> _FakeProc:
        procs.append(_FakeProc(argv, _browse_lines(["a"])))
        return procs[-1]

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    assert discovery._browse_dnssd_names(0.01) == (["a"], 0)
    assert procs[0].terminated and procs[0].stdout.closed


def test_addresses_past_the_raw_cap_are_counted() -> None:
    """EX-7: a record that repeats one address 16 times and then lists more is truncated, never silently cut."""
    raw = discovery._raw("a", "a.local.", 8000, ["192.168.1.2"] * 16 + ["192.168.1.3", "192.168.1.4"], {})
    report = build_report(_Browse(records=[raw]), pins={}, dial=lambda *a, **k: None)
    assert report.devices[0].addresses == ("192.168.1.2",) and report.dropped_addresses == 2 and report.truncated


def test_truncated_is_refused_as_an_extra_key() -> None:
    with pytest.raises(ValueError):
        DiscoveryReport(extra={"truncated": False})


def test_no_robot_session_is_opened_by_discovery_code() -> None:
    """AR-9 (§7 rules 3 and 4): discovery, relocate and the CLI around them never name ``ReachyMini``."""
    import ast
    from pathlib import Path

    import maxim

    src = Path(maxim.__file__).resolve().parent
    for rel in ("hardware/reachy/discovery.py", "devices/_write.py", "devices/_read.py", "cli_device.py"):
        tree = ast.parse((src / rel).read_text(encoding="utf-8"))
        named = [
            n for n in ast.walk(tree)
            if (isinstance(n, ast.Name) and n.id == "ReachyMini") or (isinstance(n, ast.Attribute) and n.attr == "ReachyMini")
            or (isinstance(n, ast.alias) and n.name.split(".")[-1] == "ReachyMini")
        ]  # fmt: skip
        assert named == [], rel


# ── delta round 1 folds (DX-5, DX-6, DA-2) ─────────────────────────────────────────────────────────────────────


class _StuckProc(_FakeProc):
    def wait(self, timeout: float | None = None) -> int:
        raise subprocess.TimeoutExpired(self.argv, timeout or 0)


def test_a_dns_sd_that_will_not_die_is_refused_and_its_pipe_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    """AR-8 (DX-5): a child that survives kill is ``DiscoveryUnavailable``, and the reader is still joined and the
    pipe still closed."""
    procs: list[_StuckProc] = []

    def fake_popen(argv: list[str], **_k: Any) -> _StuckProc:
        procs.append(_StuckProc(argv, _browse_lines(["a"])))
        return procs[-1]

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    with pytest.raises(DiscoveryUnavailable) as info:
        discovery._browse_dnssd_names(0.01)
    assert isinstance(info.value.__cause__, subprocess.TimeoutExpired) and procs[0].stdout.closed


def test_the_offline_refusal_says_what_to_do(monkeypatch: pytest.MonkeyPatch) -> None:
    """WI-3 (DX-6): the offline refusal carries its own hint, not the generic connect one."""
    monkeypatch.setattr(_offline, "is_offline", lambda: True)
    with pytest.raises(DiscoveryUnavailable) as info:
        discovery.refuse_if_offline("devices.discover")
    assert "offline" in info.value.fix_hint and "Go online" in info.value.fix_hint


def test_relocate_hints_are_scoped_to_network_entries() -> None:
    """WI-3 (DX-6, DW-3): the hints name relocate, and only for a network entry."""
    from maxim.exceptions import DeviceIdentityError, DeviceUnreachable

    for cls in (DeviceUnreachable, DeviceIdentityError):
        assert "maxim device relocate <name>" in cls.fix_hint and "not a tunnel or onboard" in cls.fix_hint


def test_a_property_name_is_refused_as_an_extra_key_everywhere() -> None:
    """DA-2: ``_check_extra`` refuses any property name, for every type that uses it."""
    from maxim.hardware.reachy.probe import ProbeOutcome

    with pytest.raises(ValueError):
        ProbeOutcome(target="192.168.1.2", extra={"reachable": True})
    assert ProbeOutcome(target="192.168.1.2", extra={"note": 1}).extra["note"] == 1
    from maxim.hardware.devices_types import DevicePin

    with pytest.raises(ValueError, match="fields or properties"):  # DA2-4: DevicePin's is_pinned too
        DevicePin(extra={"is_pinned": True})


def test_refusal_kind_counts_a_later_subclass() -> None:
    """DA2-6/EX2-1: the handler records class names, so a later subclass must still count."""
    from maxim.devices._read import refusal_kind
    from maxim.exceptions import DeviceLocalRefused

    class DeviceLocalLater(DeviceLocalRefused):
        pass

    a, b = "192.168.1.2", "192.168.1.3"
    assert refusal_kind([(a, "DeviceLocalLater"), (b, "DeviceLocalRefused")], answered=False) == "local"
    assert refusal_kind([(a, "DeviceLocalLater"), (b, "DeviceConfigRefused")], answered=False) == "config"
    # a local refusal amid other outcomes may hide the pin too (EX4-1)
    assert refusal_kind([(a, "DeviceLocalLater"), (b, "DeviceUnreachable")], answered=False) == "config"
    assert refusal_kind([(a, "DeviceLocalRefused")], answered=True) == "config"
    # step 2's version refusal outranks every-candidate-local (EX3-1)
    assert refusal_kind([(a, "DeviceLocalRefused")], answered=False, current=(b, "DeviceConfigRefused")) == "config"
    assert refusal_kind([(a, "DeviceUnreachable")], answered=True) is None
    assert refusal_kind([], answered=False) is None


def test_sdk_pre_pivot_is_false_for_no_sdk() -> None:
    """EX4-4: a missing SDK is ``sdk_missing``, not "pre-pivot"; the pivot itself is post-pivot."""
    from maxim.hardware.reachy.probe import sdk_pre_pivot

    assert (sdk_pre_pivot(None), sdk_pre_pivot((1, 4)), sdk_pre_pivot((1, 5))) == (False, True, False)


@pytest.mark.parametrize(
    ("sdk", "daemon", "era", "local"),
    [
        (None, (1, 8), "sdk_missing", True),
        ((1, 4), (1, 8), "era_mismatch", True),
        ((1, 8), (1, 9), "minor_drift", False),
        ((1, 5), (1, 6), "minor_drift", False),  # the pivot boundary itself is post-pivot (EX3-3)
    ],
)
def test_only_a_local_sdk_no_robot_could_pass_is_local(sdk, daemon, era, local) -> None:
    """DX-1/EX2-4: no SDK, or one before the 1.5 pivot, refuses every daemon; a minor drift is that daemon's."""
    from maxim.exceptions import DeviceConfigRefused, DeviceLocalRefused
    from maxim.hardware.reachy import identity
    from maxim.hardware.reachy.probe import ProbeOutcome

    outcome = ProbeOutcome(
        target="192.168.1.2", address="192.168.1.2", version="1.9.0", state="running", hardware_id="0" * 16,
        sdk_version=sdk, daemon_version=daemon, era=era,
    )  # fmt: skip
    refused = identity.transport_error(outcome, label="pinned robot 'x'")
    assert isinstance(refused, DeviceConfigRefused) and isinstance(refused, DeviceLocalRefused) is local
