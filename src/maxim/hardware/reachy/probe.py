"""One probe of a Reachy Mini daemon, REST/TCP only (#1806 PR 0).

``probe_daemon`` is the single copy of the probe that ``maxim doctor`` (``doctor/checks.py::_check_one_robot``),
``maxim-diagnostics`` (``utils/reachy_diagnostics.py``) and ``ReachyMiniController.connect``'s pre-checks used to
carry each on their own. Each consumer keeps its own policy over the one :class:`ProbeOutcome`: doctor grades it
into warn/fail rows, the controller treats a failed status read as non-fatal (and takes the #1704 pre-connect
``media_released`` from it), and :func:`refusal` is the one strict reading.

The sequence mirrors the hardware-validated one (``docs/embodiment/reachy_mini/troubleshooting.md``):

1. **name resolution** -- an IPv4 literal is used as is; a name is resolved ONCE to IPv4 (``gethostbyname``, which
   sidesteps the getaddrinfo IPv6-first flake), and every later stage dials that literal;
2. **TCP :8000** -- the daemon's single WS-era control port (FastAPI + ``/ws/sdk``);
3. **``GET /api/daemon/status``** -- through ``utils/http.py::fetch_url(address_policy="private", strict=True)``,
   so the robot is dialled directly (never through a proxy that could answer for a robot it never reached) and a
   public address is refused on the address actually dialled (#824/#921); ``deadline_s`` bounds the whole request
   (#1715);
4. **SDK/daemon era + minor-version match** against the locally installed ``reachy-mini`` package metadata;
5. **daemon ``state``**.

Nothing here opens ``ReachyMini(``, starts a tunnel or sends a command: the probe never actuates.

The status fields (``hardware_id``, ``wlan_ip``, the sim flags, ``robot_name``, ``version``) are UNTRUSTED daemon
text: they are type-checked and bounded (:func:`_bounded`) before they are stored. ``hardware_id`` is compared
with a pin (:func:`identity_failure`, #1806 PR 1b) but is identity, not authentication: it is public.
"""

from __future__ import annotations

import ipaddress
import socket
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, TypeGuard

from maxim.exceptions import (
    DeviceIdentityError,
    DeviceIdentityMismatch,
    DeviceIdentityUnreported,
    MaximConnectionError,
)

from maxim.hardware.devices_types import DevicePin, _check_extra, sanitise_reported

if TYPE_CHECKING:
    from maxim.hardware.config import RobotConfig

DAEMON_PORT = 8000
# The SDK range the `reachy` extra installs, and the one every fix hint names. The pinned path refuses any SDK/daemon
# minor drift (``transport_refusal``), so the extra tracks the minor line of the daemon Maxim is tested against
# (reachy-mini 1.8.x; owner 2026-12-05). Bump it, with pyproject's ``reachy`` extra, when that daemon moves.
# tests/unit/test_reachy_sdk_pin.py holds the two equal.
SDK_REQUIREMENT = "reachy-mini>=1.8.3,<1.9"


def sdk_minor_line() -> tuple[int, int]:
    """(major, minor) of ``SDK_REQUIREMENT``'s floor: the daemon minor line Maxim is tested against."""
    line = parse_major_minor(SDK_REQUIREMENT.split(">=", 1)[1].split(",", 1)[0])
    if line is None:
        raise ValueError(f"SDK_REQUIREMENT has no parseable >= floor: {SDK_REQUIREMENT!r}")
    return line


STATUS_PATH = "/api/daemon/status"
_MAX_FIELD_LEN = 128

ProbeStage = Literal["unsupported", "resolve", "tcp", "status"]
EraVerdict = Literal["match", "minor_drift", "era_mismatch", "sdk_missing", "unknown"]


@dataclass(frozen=True)
class ProbeOutcome:
    """What one :func:`probe_daemon` call found. Runtime-only, never persisted today.

    CC3 path (a) (docs/agents/persistence-config.md §3): every field is defaulted and ``extra`` is the escape hatch,
    because #1806 PR 1 carries this outcome into the device registry's preflight and the controller's step 1, and
    later PRs add fields. ``__post_init__`` refuses an ``extra`` key that names a declared field or a property.

    ``failure`` is the first stage that failed (``None``: the status was read). ``address`` is the IPv4 literal the
    TCP and status stages dialled (``None`` when resolution failed). ``error`` is a bounded, printable description
    of the failure. The status fields are ``None`` unless the daemon reported a value of the expected JSON type.
    """

    target: str = ""
    port: int = DAEMON_PORT
    address: str | None = None
    failure: ProbeStage | None = None
    error: str | None = None
    # GET /api/daemon/status, type-checked and bounded (untrusted daemon text)
    version: str | None = None
    state: str | None = None
    media_released: bool | None = None
    hardware_id: str | None = None
    wlan_ip: str | None = None
    simulation_enabled: bool | None = None
    mockup_sim_enabled: bool | None = None
    robot_name: str | None = None
    # era / minor-version match: (major, minor) of the local SDK and the daemon
    sdk_version: tuple[int, int] | None = None
    daemon_version: tuple[int, int] | None = None
    era: EraVerdict = "unknown"
    extra: dict[str, Any] = field(default_factory=dict, hash=False, compare=False)

    def __post_init__(self) -> None:
        _check_extra(self, self.extra)  # fields and properties (review PR 3 DA-2)

    @property
    def reachable(self) -> bool:
        """The daemon port accepted a TCP connection (the status may still be unreadable)."""
        return self.failure is None or self.failure == "status"

    @property
    def status_read(self) -> bool:
        return self.failure is None


class DaemonStatusUnreadable(MaximConnectionError):
    """``GET /api/daemon/status`` gave no JSON object (a pre-1.5 daemon, a moved endpoint, a refused address).

    Under the stable ``maxim.exceptions.MaximConnectionError`` (review A7), so a caller catching connection
    failures catches it too.
    """


# ─── the seams (tests patch these module attributes; production calls them through the module) ───


def parse_major_minor(version: str) -> tuple[int, int] | None:
    """``"1.8.3"`` -> ``(1, 8)``; ``None`` for anything unparseable."""
    try:
        parts = version.split(".")
        return (int(parts[0]), int(parts[1]))
    except (ValueError, IndexError, AttributeError):
        return None


def installed_sdk_version() -> tuple[int, int] | None:
    """(major, minor) of the locally installed reachy-mini SDK, or ``None`` when it is not installed.

    Package metadata, not ``__version__``: pre-1.5 (zenoh-era) SDKs have no ``__version__`` attribute, so metadata
    is the only probe that works across the v1.5.0 pivot.
    """
    from importlib.metadata import PackageNotFoundError, version

    try:
        return parse_major_minor(version("reachy-mini"))
    except PackageNotFoundError:
        return None


_IPV6_NOT_PROBED = "IPv6 host: not probed (the daemon probe is IPv4 only)"


def connects_as_given(outcome: "ProbeOutcome") -> bool:
    """Whether an UNPINNED robot run skips the pre-check and dials this target as typed: an unprobed (IPv6) ``host:``.

    The ONE rule doctor and ``ReachyMiniController._precheck_daemon`` share, so doctor never reports "connects as
    given" for a target the run will skip (review D1). ``"unsupported"`` only arises for an IPv6 literal or, with
    ``explicit_host``, an IPv6-only ``host:`` name. It is the legacy, unpinned rule only: a pinned entry goes through
    ``identity.pinned_refusal``, which refuses ``"unsupported"`` (IPv6 is out of v1), and never reaches this
    (PR 0 review A5).
    """
    return outcome.failure == "unsupported"


@dataclass(frozen=True)
class DialTarget:
    """Where a robots.yaml Reachy entry is probed, and how the operator gave it (#1806 PR 1c).

    ``explicit_host`` is :func:`probe_daemon`'s flag and the "dialled as given" rule: True only for ``host:``, which an
    unpinned run hands the SDK verbatim. ``typed`` is True for ``host:`` or ``hostname:`` (the operator wrote the
    address; doctor's fix wording). A ``hostname:`` is a name RE-RESOLVED at each connect (§4.2), so, like a derived
    ``<daemon name>.local``, the SDK gets the resolved IPv4 address and no second (IPv6) lookup is paid (review E2).
    In-process only (never persisted or sent); CC3 does not apply.
    """

    target: str
    explicit_host: bool
    typed: bool = False


def dial_target(*, host: object, hostname: object, daemon_name: object, pinned: bool) -> DialTarget | None:
    """THE address rule for a Reachy entry (#1806 PR 1c, approach note §4.2; PR 0 delta-2 A5), or ``None``.

    ``host:``, else ``hostname:`` (the name to re-resolve when ``host:`` is absent), each typed by the operator.
    Otherwise an UNPINNED entry derives ``<daemon name>.local`` (``_`` becomes ``-``) from the daemon name it is
    given, and ``None`` when it has none; a PINNED entry gets ``None``: its candidates come only from
    ``host:``/``hostname:``, so the daemon name never chooses where a pinned robot is looked for. The one copy the
    controller's pre-checks and doctor share, so ``explicit_host`` is derived once. The device cache, a pinned
    entry's second candidate, arrives with ``device_state.json`` (PR 1d). Empty strings count as unset.
    """
    if host:
        return DialTarget(str(host), True, typed=True)
    if hostname:
        return DialTarget(str(hostname), False, typed=True)
    if pinned or not daemon_name:
        return None
    return DialTarget(str(daemon_name).replace("_", "-") + ".local", False)


def _is_ipv6_literal(name: str) -> bool:
    try:
        ipaddress.IPv6Address(name.strip("[]"))
    except ValueError:
        return False
    return True


def _has_ipv6_address(name: str) -> bool:
    """Whether ``name`` resolves to an IPv6 address (it failed the IPv4 lookup): an AAAA-only host."""
    try:
        return bool(socket.getaddrinfo(name, None, socket.AF_INET6))
    except OSError:
        return False


def resolve_ipv4(name: str, *, timeout: float) -> str:
    """``name`` as one canonical IPv4 literal: an IPv4 literal is returned as is, a name is resolved once.

    Raises ``OSError`` (``socket.gaierror``) when the name does not resolve.
    """
    try:
        return str(ipaddress.IPv4Address(name))
    except ValueError:
        pass  # not an IPv4 literal: resolve the name below
    old_timeout = socket.getdefaulttimeout()
    socket.setdefaulttimeout(timeout)
    try:
        return socket.gethostbyname(name)
    finally:
        socket.setdefaulttimeout(old_timeout)


def tcp_connect_error(address: str, port: int, *, timeout: float) -> str | None:
    """``None`` when ``address:port`` accepts a TCP connection, else a short description of why not."""
    try:
        with socket.create_connection((address, port), timeout=timeout):
            return None
    except socket.timeout:
        return f"connection timeout after {timeout:.1f}s"
    except ConnectionRefusedError:
        return "connection refused"
    except OSError as e:
        return _bounded(f"{type(e).__name__}: {e}") or type(e).__name__


def read_daemon_status(address: str, port: int, *, deadline_s: float) -> dict[str, Any]:
    """The daemon's ``/api/daemon/status`` JSON object, read directly (never through a proxy) from a private address.

    Raises :class:`DaemonStatusUnreadable` for a transport failure, a non-2xx status, a body that is not JSON, or
    JSON that is not an object.
    """
    from maxim.utils import http as maxim_http

    url = f"http://{address}:{port}{STATUS_PATH}"
    try:
        body = maxim_http.fetch_url(
            url, timeout=deadline_s, deadline_s=deadline_s, address_policy="private", strict=True
        ).json()
    except (maxim_http.HTTPError, ValueError) as e:
        raise DaemonStatusUnreadable(_bounded(f"{type(e).__name__}: {e}") or type(e).__name__) from e
    if not isinstance(body, dict):
        raise DaemonStatusUnreadable(f"status body is a JSON {type(body).__name__}, not an object")
    return body


# ─── the probe ───


def _bounded(value: Any) -> str | None:
    """A daemon-reported string, made safe to store and log: :func:`~maxim.hardware.devices_types.sanitise_reported`."""
    return sanitise_reported(value, limit=_MAX_FIELD_LEN)


def _flag(value: Any) -> bool | None:
    return value if isinstance(value, bool) else None


def sdk_pre_pivot(version: tuple[int, int] | None) -> TypeGuard[tuple[int, int]]:
    """``version`` is before the v1.5.0 zenoh->WebSocket pivot: no daemon this controller speaks to accepts it."""
    return version is not None and version < (1, 5)


def _era(sdk: tuple[int, int] | None, daemon: tuple[int, int] | None) -> EraVerdict:
    """The v1.5.0 zenoh->WebSocket pivot rule doctor has always applied, now in one place (:func:`sdk_pre_pivot`)."""
    if sdk is None:
        return "sdk_missing"
    if daemon is None:
        return "unknown"
    if sdk_pre_pivot(sdk) != sdk_pre_pivot(daemon) or sdk_pre_pivot(sdk):
        return "era_mismatch"
    if daemon != sdk:
        return "minor_drift"
    return "match"


def probe_daemon(
    host_or_ip: str, *, port: int = DAEMON_PORT, deadline_s: float, explicit_host: bool = False
) -> ProbeOutcome:
    """Probe the Reachy daemon at ``host_or_ip``: resolve -> TCP ``port`` -> status -> era -> state.

    ``deadline_s`` bounds EACH network stage on its own (the lookup, the TCP connect, the status read), as the
    three copies this replaced did: one shared budget let a slow lookup starve the later stages, so a slow
    resolver read as "daemon port unreachable" (review E2). A name lookup itself is not interruptible, the same
    residual ``fetch_url`` states for DNS; ``resolve_ipv4`` also sets the process-global socket default timeout
    around the lookup (carried over from the copies it replaced; not thread-safe, a stated residual).

    The probe is IPv4 only. An IPv6 literal is ``failure="unsupported"``; so is a name with only an IPv6 address,
    but that second lookup runs ONLY for an operator-typed ``explicit_host`` (``host:``, see :func:`dial_target`), the
    one case an unpinned robot run connects to as given (:func:`connects_as_given`). An unresolvable
    ``<name>.local`` stays ``"resolve"``, exactly as before #1806, and an untyped name never pays a second mDNS wait; a typed `host: x.local` that fails the IPv4
    lookup does pay one more (unbounded) lookup before its refusal (reviews E1, D1, D4; round 2 N4). Never raises
    for a network outcome: every failure is recorded as ``ProbeOutcome.failure`` + ``error``.
    """
    if not (isinstance(deadline_s, (int, float)) and deadline_s > 0):
        raise ValueError(f"deadline_s must be a positive number of seconds, got {deadline_s!r}")
    target = str(host_or_ip)
    sdk = installed_sdk_version()
    if _is_ipv6_literal(target):
        return ProbeOutcome(target=target, port=port, failure="unsupported", error=_IPV6_NOT_PROBED)
    try:
        address = resolve_ipv4(target, timeout=deadline_s)
    except OSError as e:
        if explicit_host and _has_ipv6_address(target):
            return ProbeOutcome(target=target, port=port, failure="unsupported", error=_IPV6_NOT_PROBED)
        return ProbeOutcome(
            target=target, port=port, failure="resolve", error=_bounded(f"{target} does not resolve: {e}")
        )
    tcp_error = tcp_connect_error(address, port, timeout=deadline_s)
    if tcp_error is not None:
        return ProbeOutcome(target=target, port=port, address=address, failure="tcp", error=tcp_error)
    try:
        status = read_daemon_status(address, port, deadline_s=deadline_s)
    except DaemonStatusUnreadable as e:
        return ProbeOutcome(target=target, port=port, address=address, failure="status", error=str(e), sdk_version=sdk)
    return outcome_from_status(status, target=target, port=port, address=address, sdk=sdk)


def _status_field(status: Any, name: str) -> Any:
    """``name`` from a REST JSON object or an SDK ``DaemonStatus`` model; an Enum (``DaemonState``) as its value."""
    value = status.get(name) if isinstance(status, dict) else getattr(status, name, None)
    return getattr(value, "value", value)


def outcome_from_status(
    status: Any, *, target: str, address: str, port: int = DAEMON_PORT, sdk: tuple[int, int] | None = None
) -> ProbeOutcome:
    """A read daemon status as a :class:`ProbeOutcome`: the ONE parse of its fields (#1806 PR 1b review A4).

    ``status`` is the REST ``/api/daemon/status`` JSON object (:func:`probe_daemon`) or the SDK session's own
    ``DaemonStatus`` model (``identity.session_outcome``), so both are type-checked and bounded the same way and
    :func:`identity_failure` judges them by one rule.
    """
    version = _bounded(_status_field(status, "version"))
    daemon_mm = parse_major_minor(version) if version else None
    return ProbeOutcome(
        target=target,
        port=port,
        address=address,
        version=version,
        state=_bounded(_status_field(status, "state")),
        media_released=_flag(_status_field(status, "media_released")),
        hardware_id=_bounded(_status_field(status, "hardware_id")),
        wlan_ip=_bounded(_status_field(status, "wlan_ip")),
        simulation_enabled=_flag(_status_field(status, "simulation_enabled")),
        mockup_sim_enabled=_flag(_status_field(status, "mockup_sim_enabled")),
        robot_name=_bounded(_status_field(status, "robot_name")),
        sdk_version=sdk,
        daemon_version=daemon_mm,
        era=_era(sdk, daemon_mm),
    )


IdentityFailure = Literal["simulation", "unreported", "mismatch"]


def simulation_reason(outcome: ProbeOutcome) -> str | None:
    """Why the daemon in ``outcome`` is not the HARDWARE backend, or ``None``: ``simulation_enabled`` and
    ``mockup_sim_enabled`` must both be ``False`` (a running daemon reports concrete bools; a missing flag is not
    "off"). The one rule :func:`identity_failure` and ``identity.read_identity`` (``maxim device add``/``repin``,
    which read an id rather than compare one) share."""
    if outcome.simulation_enabled is False and outcome.mockup_sim_enabled is False:
        return None
    where = f"{outcome.address or outcome.target}:{outcome.port}"
    return (
        f"the daemon at {where} does not report the hardware backend (simulation_enabled="
        f"{outcome.simulation_enabled!r}, mockup_sim_enabled={outcome.mockup_sim_enabled!r})"
    )


def identity_failure(outcome: ProbeOutcome, pin: DevicePin) -> tuple[IdentityFailure, str] | None:
    """Why the daemon in ``outcome`` is not provably the robot ``pin`` names, or ``None`` when it is (#1806 PR 1b).

    The ONE identity rule: ``identity.pinned_refusal`` (the controller's step 1 over REST, its re-probe, and
    doctor), :func:`refusal`, and the controller's step 3 (the SDK session's own status, through the same
    :class:`ProbeOutcome` shape) all call it. A pinned entry
    needs the HARDWARE daemon: ``simulation_enabled`` and ``mockup_sim_enabled`` must both be ``False`` (a running
    daemon reports concrete bools; a missing flag is not "off"). A null ``hardware_id`` never matches (it is null off
    Linux): ``"unreported"``, a distinct cause from ``"mismatch"``. An unpinned ``pin`` is a caller error, never a
    silent pass: there is nothing to verify against.
    """
    if not pin.is_pinned:
        raise ValueError("identity_failure needs a pinned DevicePin; an unpinned entry has nothing to verify")
    where = f"{outcome.address or outcome.target}:{outcome.port}"
    simulated = simulation_reason(outcome)
    if simulated is not None:
        return ("simulation", f"{simulated}; the entry pins hardware_id {pin}")
    if outcome.hardware_id is None:
        return (
            "unreported",
            f"identity not reported: the daemon at {where} gives no hardware_id (the entry pins {pin})",
        )
    if not pin.matches(outcome.hardware_id):
        return (
            "mismatch",
            f"identity mismatch: the daemon at {where} reports hardware_id {outcome.hardware_id}, the entry pins {pin}",
        )
    return None


IDENTITY_FAILURE_ERRORS: dict[IdentityFailure, type[DeviceIdentityError]] = {
    "simulation": DeviceIdentityMismatch,
    "unreported": DeviceIdentityUnreported,
    "mismatch": DeviceIdentityMismatch,
}
"""The ONE mapping from an :func:`identity_failure` kind to its typed error (the controller raises it; doctor
reads its ``fix_hint``)."""


def refusal(outcome: ProbeOutcome, entry: RobotConfig | None = None) -> str | None:
    """Why a strict consumer must NOT go on to connect to this daemon, or ``None`` when nothing refuses.

    :func:`transport_refusal`, then, for an ``entry`` that pins ``hardware_id:`` (#1806 PR 1b),
    :func:`identity_failure`'s reason. An unpinned entry is not identity-checked (nothing to compare), exactly as
    before. ``maxim doctor`` reports ok only when this is ``None``. A pinned connect classifies the two halves
    separately (``identity.pinned_refusal``), never by comparing the returned text.
    """
    transport = transport_refusal(outcome)
    if transport is not None:
        return transport
    pin = entry.hardware_id if entry is not None else None
    if pin is not None and pin.is_pinned:
        failure = identity_failure(outcome, pin)
        return failure[1] if failure is not None else None
    return None


def transport_refusal(outcome: ProbeOutcome) -> str | None:
    """Why this daemon cannot be connected to at all, identity aside, or ``None`` (PR 0's strict reading).

    An unprobed (IPv6) target, an unresolvable name or a closed port (unreachable), an unreadable status, a missing
    local SDK, an era mismatch or minor-version drift, an unreadable daemon version, and a daemon ``state`` other
    than ``running`` (WS connects are refused with 1013 then). ``wlan_ip`` is not a refusal: the controller reads
    it to decide media.
    """
    if outcome.failure == "unsupported":
        return f"not probed: {outcome.error}"
    if outcome.failure == "resolve":
        return f"unreachable: {outcome.error or outcome.target + ' does not resolve'}"
    if outcome.failure == "tcp":
        return f"unreachable: daemon port {outcome.address}:{outcome.port} ({outcome.error or 'closed'})"
    if outcome.failure == "status":
        return f"daemon status unreadable at {outcome.address}:{outcome.port} ({outcome.error or 'no detail'})"
    if outcome.era == "sdk_missing":
        return "no local reachy-mini SDK installed"
    sdk = f"{outcome.sdk_version[0]}.{outcome.sdk_version[1]}" if outcome.sdk_version else "?"
    if outcome.era == "era_mismatch":
        return f"era mismatch: daemon {outcome.version} vs local SDK {sdk}.x (the v1.5.0 zenoh->WebSocket pivot)"
    if outcome.era == "minor_drift":
        return f"minor-version mismatch: daemon {outcome.version} vs local SDK {sdk}.x"
    if outcome.era == "unknown":
        return f"daemon version unreadable ({outcome.version!r})"
    if outcome.state != "running":
        return f"daemon state is {outcome.state!r}, not 'running'"
    return None


__all__ = [
    "DAEMON_PORT",
    "SDK_REQUIREMENT",
    "sdk_minor_line",
    "DaemonStatusUnreadable",
    "IDENTITY_FAILURE_ERRORS",
    "IdentityFailure",
    "ProbeOutcome",
    "identity_failure",
    "outcome_from_status",
    "transport_refusal",
    "installed_sdk_version",
    "parse_major_minor",
    "probe_daemon",
    "read_daemon_status",
    "refusal",
    "resolve_ipv4",
    "simulation_reason",
    "tcp_connect_error",
]
