"""Bounded mDNS discovery of Reachy Mini daemons (#1806 PR 3, approach note §3d; owner D31, D35, D37).

``maxim.devices.discover`` browses through here, and ``relocate`` and ``maxim device add <name>`` (no host) build on
its report. Everything an advertisement says is unauthenticated: any host on the LAN can advertise any name, host,
port, address or ``unit_id``, any number of times. So:

- **The browse is bounded while it runs** (D31, D35). The SDK's ``find_robots`` is never called: its
  ``_filter_alive`` dials every advertised address at the advertised port. On macOS this module owns the
  ``dns-sd -B`` child and its capped reader, then calls the SDK's ``_dnssd_resolve`` per name; elsewhere it runs a
  ``zeroconf`` browser whose listener only records names, then resolves each with a short timeout. At most
  :data:`MAX_NAMES` names are kept, and one total deadline bounds the resolves. Every name cut, dropped or left
  unresolved is counted, and the report is ``truncated`` when any count is non-zero.
- **Only private addresses are kept**: RFC 1918 or CGNAT (``100.64.0.0/10``) that also pass the dial hygiene
  (``identity.dial_address_refusal``). The advertised port is never dialled: liveness is a TCP connect to the
  daemon port (``probe.tcp_connect_error``), at most :data:`MAX_DIALS` per call. Nothing here reads REST or opens a
  ``ReachyMini``; the verbs that write verify over REST (``identity.read_identity``).
- **Advertised text never formats as itself** (M106's discovery half, D36/D37): the instance name, the SRV host and
  the TXT ``robot_name``/``version``/``model`` are :class:`Advertised` values, which print as ``<advertised>``
  everywhere. Only :meth:`Advertised.reveal_advertised_text` returns the text, and the architecture audit allows
  that name only in this module and ``cli_device.py`` (``utils/audit.py::advertised_reveal_violations``). Validated
  fields (IPv4 literals, a 16-hex ``claimed_id``, counts, the port) stay plain.

The offline latch is checked before anything starts, again after the browse and again after the resolves; each
refusal is :class:`~maxim.exceptions.DiscoveryUnavailable` chained from the ``OfflineRefusal``.
"""

from __future__ import annotations

import contextlib
import copy
import ipaddress
import logging
import math
import subprocess
import sys
import threading
import time
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any, NoReturn, final

from maxim.exceptions import DiscoveryUnavailable
from maxim.hardware.devices_types import (
    HARDWARE_ID_PATTERN,
    _check_extra,
    _ReadOnlyDict,
    sanitise_reported,
)

logger = logging.getLogger(__name__)

DNSSD_SERVICE_TYPE = "_reachy-mini._tcp"  # the SDK's spelling for dns-sd
ZEROCONF_SERVICE_TYPE = "_reachy-mini._tcp.local."  # reachy_mini.utils.discovery.SERVICE_TYPE
CENSUS_SITE = "devices.discover"

MAX_NAMES = 16  # distinct instance names kept per browse; the rest are counted
MAX_BROWSE_LINES = 64  # dns-sd -B lines parsed; later "Add" lines are counted
MAX_LINE_BYTES = 512  # one dns-sd line read at most this long; a longer one is read in pieces
MAX_ADDRESSES_PER_RECORD = 4
MAX_DIALS = 16  # TCP liveness checks per call
RESOLVE_GRACE_S = 8.0  # the resolves end at timeout + this, measured from the start of the browse
_FEATURE = "robot discovery (maxim discover)"
RESOLVE_TIMEOUT_MS = 1000  # zeroconf's per-name resolve
LIVENESS_TIMEOUT_S = 0.5
TIMEOUT_MAX_S = 30.0
_COUNTER_CAP = 9999  # a bounded counter: a flood reads as "at least this many"

TXT_KEYS = ("version", "robot_name", "model", "unit_id", "address")
_TXT_LIMIT = 128
_NAME_LIMIT = 64
_HOST_LIMIT = 253

_PRIVATE_NETWORKS = (
    ipaddress.IPv4Network("10.0.0.0/8"),
    ipaddress.IPv4Network("172.16.0.0/12"),
    ipaddress.IPv4Network("192.168.0.0/16"),
    ipaddress.IPv4Network("100.64.0.0/10"),  # CGNAT, which Tailscale uses
)

_PLACEHOLDER = "<advertised>"


# ─── advertised text (D37) ───


@final
class Advertised:
    """One sanitised string an mDNS advertisement chose: an instance name, an SRV host, or a TXT ``robot_name``,
    ``version`` or ``model`` (#1806 PR 3, D37).

    It formats as ``<advertised>`` through ``str``, ``repr``, ``format``, f-strings, ``%`` and logging, so a prompt,
    a log line or an exception message built from it never carries the text. ``json.dumps``, ``str.join``, ``+``
    and ``pickle`` raise. :meth:`reveal_advertised_text` returns the text; the architecture audit allows that call
    only in this module and ``cli_device.py``. The text lives in a slot whose descriptor is held privately and
    removed from the class, so ``dir()``, ``inspect.getmembers`` and ``vars()`` never show it. Immutable: attribute
    writes raise, a second ``__init__`` raises, and it cannot be subclassed. Two values compare equal when their
    texts are equal; it never equals a ``str``. Not a ``str`` subclass. Runtime-only, never persisted.
    """

    __slots__ = ("__text",)

    def __new__(cls, text: str) -> Advertised:
        self = object.__new__(cls)
        _Advertised__TEXT.__set__(self, None)
        return self

    def __init__(self, text: str) -> None:
        if _Advertised__TEXT.__get__(self, Advertised) is not None:
            raise TypeError("an Advertised value is immutable")
        if not isinstance(text, str):
            raise TypeError(f"Advertised holds a str, not {type(text).__name__}")
        _Advertised__TEXT.__set__(self, text)

    def __init_subclass__(cls, **kwargs: Any) -> NoReturn:
        raise TypeError("Advertised cannot be subclassed")

    def reveal_advertised_text(self) -> str:
        """The advertised text itself, for the operator's display and ``--json`` (``cli_device.py``) only."""
        text = _Advertised__TEXT.__get__(self, Advertised)
        if not isinstance(text, str):
            raise TypeError("this Advertised value was never initialised")
        return text

    def __str__(self) -> str:
        return _PLACEHOLDER

    def __repr__(self) -> str:
        return _PLACEHOLDER

    def __format__(self, format_spec: str) -> str:
        return _PLACEHOLDER

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Advertised):
            return NotImplemented
        return self.reveal_advertised_text() == other.reveal_advertised_text()

    def __hash__(self) -> int:
        return hash(self.reveal_advertised_text())

    def __setattr__(self, name: str, value: Any) -> NoReturn:
        raise AttributeError("an Advertised value is immutable")

    def __delattr__(self, name: str) -> NoReturn:
        raise AttributeError("an Advertised value is immutable")

    def __reduce_ex__(self, protocol: Any) -> NoReturn:
        raise TypeError("an Advertised value is not serialised (its text is unauthenticated)")

    def __getstate__(self) -> NoReturn:
        raise TypeError("an Advertised value is not serialised (its text is unauthenticated)")

    def __copy__(self) -> Advertised:
        return self

    def __deepcopy__(self, memo: Any) -> Advertised:
        return self


# The slot's descriptor, captured and removed from the class (D3d8-1), so only this module reads or writes it.
_Advertised__TEXT: Any = Advertised.__dict__["_Advertised__text"]
delattr(Advertised, "_Advertised__text")


def _advertised(value: object, *, limit: int) -> Advertised | None:
    text = sanitise_reported(value, limit=limit)
    return Advertised(text) if text is not None else None


# ─── the report ───


@dataclass(frozen=True)
class DiscoveredDevice:
    """One advertised Reachy Mini record, as :func:`discover` kept it (#1806 PR 3, §3d). Nothing here is verified.

    ``instance`` is the advertised instance name; ``host``, ``robot_name``, ``version`` and ``model`` are the SRV host
    and TXT values, each :class:`Advertised` (``None`` when absent). ``advertised_port`` is the SRV port, a hint never
    dialled. ``addresses`` are the kept IPv4 literals (private, hygiene-checked, at most
    :data:`MAX_ADDRESSES_PER_RECORD`), and ``reachable`` those that accepted a TCP connect on the daemon port.
    ``claimed_id`` is the TXT ``unit_id`` when it is 16 lowercase hex (unverified: anyone can echo a robot's id).
    ``entry`` names the robots.yaml entry whose pin equals ``claimed_id``, shown as "claims". ``duplicate_name`` is
    set when another record advertises the same name.

    Forward-compat (CC3): path (a), defaults on every field plus a read-only ``extra`` escape hatch excluded from
    equality and hashing. Runtime-only, never persisted.
    """

    instance: Advertised | None = None
    host: Advertised | None = None
    advertised_port: int | None = None
    addresses: tuple[str, ...] = ()
    reachable: tuple[str, ...] = ()
    claimed_id: str | None = None
    robot_name: Advertised | None = None
    version: Advertised | None = None
    model: Advertised | None = None
    entry: str | None = None
    duplicate_name: bool = False
    extra: Mapping[str, Any] = field(default_factory=dict, hash=False, compare=False)

    def __post_init__(self) -> None:
        _check_extra(self, self.extra)
        object.__setattr__(self, "extra", _ReadOnlyDict(copy.deepcopy(dict(self.extra))))


@dataclass(frozen=True)
class DiscoveryReport:
    """What one :func:`discover` call found (#1806 PR 3, §3d).

    ``devices``: every resolved record, in browse order, reachable or not. The counts say what was not kept:
    ``dropped_records`` (names over :data:`MAX_NAMES`, or browse lines over the cap), ``unresolved_records`` (names
    that returned nothing, or were skipped at the deadline), ``dropped_addresses`` (addresses that were not private,
    failed the dial hygiene or were over the per-record cap) and ``unchecked_addresses`` (kept addresses past
    :data:`MAX_DIALS`). :attr:`truncated` is true when any count is non-zero: then a single match cannot be trusted. It
    is a property, so ``dataclasses.fields``/``asdict`` omit it: a serialiser must write it explicitly (``--json``
    does).

    Forward-compat (CC3): path (a), defaults on every field plus a read-only ``extra`` escape hatch excluded from
    equality and hashing. Runtime-only, never persisted.
    """

    devices: tuple[DiscoveredDevice, ...] = ()
    dropped_records: int = 0
    unresolved_records: int = 0
    dropped_addresses: int = 0
    unchecked_addresses: int = 0
    extra: Mapping[str, Any] = field(default_factory=dict, hash=False, compare=False)

    def __post_init__(self) -> None:
        _check_extra(self, self.extra)
        object.__setattr__(self, "extra", _ReadOnlyDict(copy.deepcopy(dict(self.extra))))

    @property
    def truncated(self) -> bool:
        return bool(
            self.dropped_records or self.unresolved_records or self.dropped_addresses or self.unchecked_addresses
        )

    def counts(self) -> str:
        """The four counts as one line, for a refusal or the CLI (numbers only)."""
        return (
            f"dropped records {self.dropped_records}, unresolved records {self.unresolved_records}, dropped addresses "
            f"{self.dropped_addresses}, unchecked addresses {self.unchecked_addresses}"
        )


@dataclass(frozen=True)
class RelocateContext:
    """What ``maxim device relocate`` shows before it moves an entry's ``host:``, and what
    ``maxim.devices.relocate``'s ``confirm=`` callback receives (#1806 PR 3, §3d).

    ``name``: the entry. ``pin``: its ``hardware_id``, which the daemon at ``address`` reported over REST.
    ``old_host``/``old_hostname``: the entry's address now (a ``hostname:`` is kept; ``host:`` overrides it).
    ``version``, ``robot_name`` and ``wlan_ip`` are the daemon's own (sanitised) REST report. ``advertised_name`` is
    the matching record's advertised name, unverified (:class:`Advertised`). ``last_seen``: when the pin was last
    session-verified. ``skipped_other_claim``: records that claimed another id and were not tried.

    Forward-compat (CC3): path (a), defaults on every field plus a read-only ``extra`` escape hatch excluded from
    equality and hashing. Runtime-only, never persisted.
    """

    name: str = ""
    pin: str = ""
    old_host: str | None = None
    old_hostname: str | None = None
    address: str = ""
    version: str | None = None
    robot_name: str | None = None
    wlan_ip: str | None = None
    advertised_name: Advertised | None = None
    last_seen: str | None = None
    skipped_other_claim: int = 0
    extra: Mapping[str, Any] = field(default_factory=dict, hash=False, compare=False)

    def __post_init__(self) -> None:
        _check_extra(self, self.extra)
        object.__setattr__(self, "extra", _ReadOnlyDict(copy.deepcopy(dict(self.extra))))

    def lines(self) -> tuple[str, ...]:
        """The REST-verified facts as plain-text lines (the advertised name is the CLI's to show, labelled)."""
        keeps = f" (hostname: {self.old_hostname} stays; host: overrides it)" if self.old_hostname else ""
        return (
            f"entry        {self.name}",
            f"pin          {self.pin} (last seen: {self.last_seen or 'never recorded'})",
            f"host: now    {self.old_host or 'not set'}{keeps}",
            f"host: new    {self.address} (reported the pin over REST; wlan_ip {self.wlan_ip or 'not reported'})",
            f"daemon       {self.robot_name or 'unnamed'}, version {self.version or 'unknown'}",
            f"not tried    {self.skipped_other_claim} record(s) claiming another hardware_id",
        )


# ─── checks ───


def validate_timeout(timeout: object, *, what: str = "timeout") -> float:
    """``timeout`` as a float when it is finite and in (0, :data:`TIMEOUT_MAX_S`], else ``ValueError``."""
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout):
        raise ValueError(f"{what} must be a finite number of seconds, not {timeout!r}")
    if not 0 < timeout <= TIMEOUT_MAX_S:
        raise ValueError(f"{what} must be more than 0 and at most {TIMEOUT_MAX_S:g} seconds, not {timeout!r}")
    return float(timeout)


def refuse_if_offline(step: str) -> None:
    """:class:`DiscoveryUnavailable`, chained from the latch's booked ``OfflineRefusal``, while it is up."""
    from maxim import _offline

    try:
        _offline.refuse_if_offline(CENSUS_SITE, step)
    except _offline.OfflineRefusal as e:
        refused = DiscoveryUnavailable(f"discovery refused (offline) {step}: browsing needs the network")
        refused.fix_hint = "Maxim is offline: finding, adding or moving a robot needs the network. Go online first."
        raise refused from e


@contextlib.contextmanager
def _dependency_refusal() -> Iterator[None]:
    """A missing optional dependency becomes :class:`DiscoveryUnavailable` with its install hint (review WI-1), so
    the CLI's refusal handler covers a base install too. Each call site names its module as a literal inside the
    ``with``, where ``scripts/lint_http_surface.py`` sees it (``EGRESS_SDK_IMPORTERS``)."""
    from maxim.utils.optional_deps import OptionalDependencyError

    try:
        yield
    except OptionalDependencyError as e:
        refused = DiscoveryUnavailable(f"discovery needs {e.import_name}, which is not installed")
        refused.fix_hint = e.fix_hint
        raise refused from e


def kept_address(value: object) -> str | None:
    """``value`` when it is a canonical IPv4 literal that passes the dial hygiene and is RFC 1918 or CGNAT."""
    from maxim.hardware.reachy import identity

    if not isinstance(value, str) or identity.dial_address_refusal(value, local_link=False) is not None:
        return None
    ip = ipaddress.IPv4Address(value)
    return value if any(ip in net for net in _PRIVATE_NETWORKS) else None


def _claimed_id(value: object) -> str | None:
    return value if isinstance(value, str) and HARDWARE_ID_PATTERN.fullmatch(value) else None


# ─── the browse ───


@dataclass
class _Raw:
    """One resolved record as the platform browser returned it; never leaves this module."""

    name: str
    host: str
    port: int
    addresses: list[str]
    properties: dict[str, str]
    over_cap: int = 0  # addresses past the raw cap, never looked at but counted as dropped (review EX-7)


_RAW_ADDRESS_CAP = MAX_ADDRESSES_PER_RECORD * 4


def _raw(name: str, host: object, port: object, addresses: Any, properties: Mapping[str, str]) -> _Raw:
    listed = [str(a) for a in addresses]
    return _Raw(
        name=name,
        host=str(host or ""),
        port=int(port or 0) if isinstance(port, int) else 0,
        addresses=listed[:_RAW_ADDRESS_CAP],
        properties={k: v for k, v in properties.items() if k in TXT_KEYS},
        over_cap=max(0, len(listed) - _RAW_ADDRESS_CAP),
    )


@dataclass
class _Browse:
    records: list[_Raw] = field(default_factory=list)
    dropped: int = 0
    unresolved: int = 0


class _NameRecorder:
    """Distinct instance names, capped at :data:`MAX_NAMES`; the rest are counted. Thread-safe (zeroconf calls it
    from its own thread; the dns-sd reader from its reader thread). Never resolves anything itself. With ``suffix``,
    a name outside the service type (a spoofed PTR alias, which zeroconf queues unchecked) is dropped and counted,
    never resolved (review EX-1)."""

    def __init__(self, suffix: str = "") -> None:
        self._suffix = suffix
        self._lock = threading.Lock()
        self.names: list[str] = []
        self.dropped = 0

    def record(self, name: str) -> None:
        with self._lock:
            if name in self.names:
                return
            if (
                len(self.names) >= MAX_NAMES
                or len(name) > _HOST_LIMIT
                or not name.isprintable()
                or not name.endswith(self._suffix)
                or (bool(self._suffix) and name == self._suffix)  # an empty instance label (review DX-3)
            ):
                self.dropped = min(self.dropped + 1, _COUNTER_CAP)
                return
            self.names.append(name)

    def count_dropped(self) -> None:
        with self._lock:
            self.dropped = min(self.dropped + 1, _COUNTER_CAP)

    def snapshot(self) -> tuple[list[str], int]:
        with self._lock:
            return list(self.names), self.dropped

    # zeroconf's ServiceListener protocol: record the name, never resolve on the browser thread
    def add_service(self, zc: Any, type_: str, name: str) -> None:
        self.record(name)

    def update_service(self, zc: Any, type_: str, name: str) -> None:
        self.record(name)

    def remove_service(self, zc: Any, type_: str, name: str) -> None:
        return None


def parse_dnssd_add(line: str) -> str | None:
    """The instance name on a ``dns-sd -B`` "Add" line, as the SDK's ``_dnssd_browse`` parses it, else ``None``."""
    if "Add" not in line:
        return None
    idx = line.find(DNSSD_SERVICE_TYPE)
    if idx < 0:
        return None
    name = line[idx + len(DNSSD_SERVICE_TYPE) :].lstrip(".").strip()
    return name or None


def _read_dnssd_lines(stream: Any, names: _NameRecorder) -> None:
    """The dns-sd -B reader: parses at most :data:`MAX_BROWSE_LINES` lines of at most :data:`MAX_LINE_BYTES`; a later
    "Add" line counts as dropped (it may hold a name)."""
    parsed = 0
    while True:
        raw = stream.readline(MAX_LINE_BYTES)
        if not raw:
            return
        line = raw.decode(errors="replace")
        if parsed >= MAX_BROWSE_LINES:
            if "Add" in line:
                names.count_dropped()
            continue
        parsed += 1
        name = parse_dnssd_add(line)
        if name is not None:
            names.record(name)


def _browse_dnssd_names(timeout: float) -> tuple[list[str], int]:
    """Run ``dns-sd -B`` for ``timeout`` seconds (Maxim's own child and reader, D3d2-5), then stop it."""
    from maxim.utils.child_env import child_env

    try:
        proc = subprocess.Popen(  # noqa: S603 -- a fixed argv, no shell
            ["dns-sd", "-B", DNSSD_SERVICE_TYPE],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL,
            env=child_env(),
        )
    except OSError as e:
        raise DiscoveryUnavailable(f"discovery could not start dns-sd ({type(e).__name__})") from e
    names = _NameRecorder()
    reader = threading.Thread(target=_read_dnssd_lines, args=(proc.stdout, names), daemon=True)
    reader.start()
    try:
        reader.join(timeout)
    finally:
        try:
            _stop(proc)
        finally:  # a stuck child still gets the reader joined and the pipe closed (review DX-5)
            reader.join(1.0)
            if proc.stdout is not None and not reader.is_alive():
                proc.stdout.close()  # the pipe, not left to the garbage collector (review EX-6)
    return names.snapshot()


def _stop(proc: subprocess.Popen[bytes]) -> None:
    proc.terminate()
    try:
        proc.wait(timeout=1.0)
    except subprocess.TimeoutExpired:
        logger.warning("dns-sd did not exit after terminate; killing it")
        proc.kill()
        try:
            proc.wait(timeout=1.0)
        except subprocess.TimeoutExpired as e:
            raise DiscoveryUnavailable("discovery could not stop its dns-sd browser") from e


def _browse_dnssd(timeout: float, deadline: float) -> _Browse:
    """darwin: Maxim's bounded ``dns-sd -B``, then the SDK's ``_dnssd_resolve`` per name until ``deadline``."""
    from maxim.utils.optional_deps import require_optional_dependency

    with _dependency_refusal():
        require_optional_dependency("reachy_mini", feature=_FEATURE)
    from reachy_mini.utils import discovery as sdk_discovery

    resolve = getattr(sdk_discovery, "_dnssd_resolve", None)
    if not callable(resolve):  # a reachy-mini patch renamed the private helper (pinned by a dev-box test)
        raise DiscoveryUnavailable("the installed reachy-mini has no _dnssd_resolve; discovery cannot resolve names")
    names, dropped = _browse_dnssd_names(timeout)
    refuse_if_offline("after the browse")
    found = _Browse(dropped=dropped)
    for i, name in enumerate(names):
        if time.monotonic() >= deadline:  # checked before each resolve; one resolve may overrun it (stated, §3d)
            found.unresolved += len(names) - i
            break
        try:
            robot = resolve(name, DNSSD_SERVICE_TYPE)
        except (ValueError, OSError) as e:  # an over-long advertised host is a UnicodeError in getaddrinfo (EX-2)
            logger.info("discovery: an advertised name did not resolve (%s); counted as unresolved", type(e).__name__)
            robot = None
        if robot is None:
            found.unresolved += 1
            continue
        props = {str(k): str(v) for k, v in dict(robot.properties).items()}
        found.records.append(_raw(name, robot.host, robot.port, robot.addresses, props))
    return found


def _decoded(value: object) -> str:
    return value.decode(errors="replace") if isinstance(value, bytes) else str(value)


def _browse_zeroconf(timeout: float, deadline: float) -> _Browse:
    """Elsewhere (D35): a ``zeroconf`` browser whose listener only records names; after ``timeout``, one
    ``get_service_info`` per name (:data:`RESOLVE_TIMEOUT_MS`) until ``deadline``."""
    from maxim.utils.optional_deps import require_optional_dependency

    with _dependency_refusal():
        zeroconf = require_optional_dependency("zeroconf", feature=_FEATURE)
    try:
        zc = zeroconf.Zeroconf()
    except (zeroconf.Error, OSError) as e:
        raise DiscoveryUnavailable(f"discovery could not start mDNS ({type(e).__name__})") from e
    try:
        names = _NameRecorder(suffix="." + ZEROCONF_SERVICE_TYPE)
        browser = zeroconf.ServiceBrowser(zc, ZEROCONF_SERVICE_TYPE, listener=names)
        try:
            time.sleep(timeout)
        finally:
            browser.cancel()
        listed, dropped = names.snapshot()
        refuse_if_offline("after the browse")
        found = _Browse(dropped=dropped)
        for i, name in enumerate(listed):
            if time.monotonic() >= deadline:
                found.unresolved += len(listed) - i
                break
            try:
                info = zc.get_service_info(ZEROCONF_SERVICE_TYPE, name, timeout=RESOLVE_TIMEOUT_MS)
            except zeroconf.BadTypeInNameException as e:  # one malformed name never sinks the browse (EX-1)
                logger.info("discovery: an advertised name was malformed (%s); counted as unresolved", type(e).__name__)
                info = None
            if info is None:
                found.unresolved += 1
                continue
            props = {_decoded(k): _decoded(v) for k, v in dict(info.properties or {}).items() if v is not None}
            addresses = info.parsed_addresses(zeroconf.IPVersion.V4Only)
            short = name.removesuffix("." + ZEROCONF_SERVICE_TYPE)
            found.records.append(_raw(short, info.server, info.port, addresses, props))
        return found
    except (zeroconf.Error, OSError) as e:
        raise DiscoveryUnavailable(f"discovery failed during the mDNS browse ({type(e).__name__})") from e
    finally:
        zc.close()


def _browse(timeout: float) -> _Browse:
    deadline = time.monotonic() + timeout + RESOLVE_GRACE_S
    if sys.platform == "darwin":
        return _browse_dnssd(timeout, deadline)
    return _browse_zeroconf(timeout, deadline)


# ─── from raw records to the report ───


def _record_addresses(raw: _Raw) -> tuple[tuple[str, ...], int]:
    """The record's kept addresses and how many were dropped. A TXT ``address`` replaces the A records, as in the
    SDK (it handles robots that share a hostname); either way only private, hygiene-clean literals are kept."""
    offered = [raw.properties["address"]] if "address" in raw.properties else list(raw.addresses)
    kept: list[str] = []
    dropped = raw.over_cap
    for value in offered:
        address = kept_address(value)
        if address is None or len(kept) >= MAX_ADDRESSES_PER_RECORD:
            dropped += 1
        elif address not in kept:
            kept.append(address)
    return tuple(kept), dropped


def _display_name(raw: _Raw) -> str | None:
    return sanitise_reported(raw.properties.get("robot_name") or raw.name, limit=_NAME_LIMIT)


def build_report(found: _Browse, *, pins: Mapping[str, str], dial: Any = None) -> DiscoveryReport:
    """Sanitise, filter and liveness-check ``found`` (§3d steps 3–5). ``pins``: pin → entry name, for the "claims"
    label. ``dial``: the TCP check (``probe.tcp_connect_error``; injectable for tests)."""
    from maxim.hardware.reachy import probe

    connect = dial if dial is not None else probe.tcp_connect_error
    names = [_display_name(raw) for raw in found.records]
    devices: list[DiscoveredDevice] = []
    dropped_addresses = 0
    unchecked = 0
    dials = 0
    for raw, display in zip(found.records, names, strict=True):
        addresses, dropped = _record_addresses(raw)
        dropped_addresses += dropped
        reachable: list[str] = []
        for address in addresses:
            if dials >= MAX_DIALS:
                unchecked += 1
                continue
            dials += 1
            if connect(address, probe.DAEMON_PORT, timeout=LIVENESS_TIMEOUT_S) is None:
                reachable.append(address)
        claimed = _claimed_id(raw.properties.get("unit_id"))
        devices.append(
            DiscoveredDevice(
                instance=_advertised(raw.name, limit=_NAME_LIMIT),
                host=_advertised(raw.host, limit=_HOST_LIMIT),
                advertised_port=raw.port if 0 < raw.port < 65536 else None,
                addresses=addresses,
                reachable=tuple(reachable),
                claimed_id=claimed,
                robot_name=_advertised(raw.properties.get("robot_name"), limit=_TXT_LIMIT),
                version=_advertised(raw.properties.get("version"), limit=_TXT_LIMIT),
                model=_advertised(raw.properties.get("model"), limit=_TXT_LIMIT),
                entry=pins.get(claimed) if claimed is not None else None,
                duplicate_name=display is not None and names.count(display) > 1,
            )
        )
    return DiscoveryReport(
        devices=tuple(devices),
        dropped_records=found.dropped,
        unresolved_records=found.unresolved,
        dropped_addresses=dropped_addresses,
        unchecked_addresses=unchecked,
    )


def discover(timeout: float, *, pins: Mapping[str, str]) -> DiscoveryReport:
    """The bounded browse, filter and liveness check behind ``maxim.devices.discover`` (§3d steps 1–5).

    The latch is checked first, then ``timeout`` is validated (finite, in (0, 30]); the latch is checked again after
    the browse and after the resolves. ``pins`` maps each registered pin to its entry name. Raises
    :class:`~maxim.exceptions.DiscoveryUnavailable` (offline, no browser, or the network refused mDNS) or
    ``ValueError``.
    """
    from maxim import _offline

    refuse_if_offline("before the browse")
    timeout = validate_timeout(timeout)
    try:
        found = _browse(timeout)
        refuse_if_offline("after the resolves")
        return build_report(found, pins=pins)
    except _offline.OfflineRefusal as e:  # the audit hook refused a spawn or a socket mid-browse
        raise DiscoveryUnavailable("discovery refused (offline) during the browse") from e
