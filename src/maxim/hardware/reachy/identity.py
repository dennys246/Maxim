"""The pure checks behind a pinned Reachy connect (#1806 PR 1b-i; approach note §4.2, §4.3).

``ReachyMiniController.connect`` runs the sequence for an entry that pins ``hardware_id:``; this module holds the
parts that need no controller state, so each is tested on its own and the controller only orders them:

- :func:`proxy_refusal`: the control path. Both SDK control clients must dial the robot direct, judged by each
  library's own resolver (``utils/http.py::sdk_client_proxies``), so ``NO_PROXY`` covering the robot is honoured
  (#1806 PR 1b-ii). :func:`media_proxy_reason`: media is allowed only when no proxy is configured at all.
- :func:`dial_address_refusal`: candidate hygiene for the address the SDK dials (canonical IPv4 only; never the
  unspecified, link-local, multicast or broadcast address; loopback only for a local link).
- :func:`onboard_proven`: the positive same-host proof. A ``localhost_only`` label proves nothing (a manual SSH
  tunnel looks the same), so the SDK's own ``get_hardware_id()``, run LOCALLY, must equal the pin.
- :func:`session_outcome`: the SDK session's own daemon status, read into the probe's :class:`ProbeOutcome` shape so
  ``probe.identity_failure`` judges the session and REST by the one rule.
- :func:`probe_candidates`: §4.2's candidate walk (``host:``/``hostname:``, then the identity's last verified address)
  through the REST pre-filter. The controller's §4.3 step 1 and ``maxim.devices.resolve`` share it (#1806 PR 1d-ii).
- :func:`read_identity`: the identity ``maxim device add``/``repin`` save, read over REST at the address being
  written, through the same refusals as a pinned connect (#1806 PR 2-ii, §4.2).
"""

from __future__ import annotations

import ipaddress
import logging
from typing import Any

from maxim.exceptions import (
    DeviceConfigRefused,
    DeviceLocalRefused,
    DeviceConnectRefused,
    DeviceIdentityMismatch,
    DeviceIdentityUnreported,
    DeviceUnreachable,
)
from maxim.hardware import device_state
from maxim.hardware.devices_types import DevicePin
from maxim.hardware.reachy import probe as reachy_probe
from maxim.utils import http as maxim_http

logger = logging.getLogger(__name__)

LOOPBACK = "127.0.0.1"


def dial_address_refusal(address: str | None, *, local_link: bool) -> str | None:
    """Why the SDK must not dial ``address`` for a pinned entry, or ``None`` when it may (§4.2 candidate hygiene).

    ``address`` is what the probe dialled (a canonical IPv4 literal). ``local_link``: the entry reaches its daemon
    on this host (a tunnel, or ``localhost_only``), so loopback is the expected address and anything else is
    refused; a networked entry may not dial loopback. CGNAT/Tailscale (100.64.0.0/10) is allowed.
    """
    if address is None:
        return "no IPv4 address to dial"
    try:
        ip = ipaddress.IPv4Address(address)
    except ValueError:
        return f"{address!r} is not a canonical IPv4 address"
    if str(ip) != address:
        return f"{address!r} is not in canonical IPv4 form"
    if local_link:
        return None if ip.is_loopback else f"a local-link entry must dial {LOOPBACK}, not {address}"
    if ip.is_loopback:
        return f"{address} is loopback: a networked entry must name the robot's own address"
    if ip.is_unspecified or ip.is_link_local or ip.is_multicast or ip == ipaddress.IPv4Address("255.255.255.255"):
        return f"{address} is not a unicast host address (unspecified, link-local, multicast or broadcast)"
    return None


def onboard_proven(pin: DevicePin) -> bool:
    """True only when this process runs ON the pinned robot: the SDK's local ``get_hardware_id()`` equals the pin.

    Through an SSH tunnel the local call returns ``None`` (no Pollen audio device here) or another robot's id. Any
    failure of the call (an SDK without the function, ``PermissionError`` from enumerating devices, a non-ASCII
    serial) is "not proven", logged, never "proven".
    """
    try:
        from reachy_mini.utils import hardware_id as sdk_hardware_id

        local = sdk_hardware_id.get_hardware_id()
    except Exception as e:  # noqa: BLE001 - any failure means "not proven" (fail-closed); it is logged
        logger.info("onboard proof unavailable (%s: %s): treating the entry as a tunnel", type(e).__name__, e)
        return False
    return pin.matches(local)


def session_outcome(mini: Any, *, address: str, timeout_s: float) -> reachy_probe.ProbeOutcome:
    """The SDK session's own daemon status (``mini.client.get_status(wait=True)``), as a :class:`ProbeOutcome`.

    ``wait=True`` blocks for the NEXT status the daemon publishes on this WebSocket (once a second), so the fields
    come from the session that will carry the motion commands, not from REST. Bounded by ``timeout_s``: the SDK
    raises ``TimeoutError`` when none arrives. Parsed by :func:`~maxim.hardware.reachy.probe.outcome_from_status`,
    the same parse as REST's.
    """
    status = mini.client.get_status(wait=True, timeout=timeout_s)
    return reachy_probe.outcome_from_status(status, target=address, address=address)


def proxy_refusal(address: str) -> DeviceLocalRefused | None:
    """The control-path proxy rule (#1806 PR 1b-ii, §4.2), or ``None``: both SDK control clients must dial direct.

    ``utils/http.py::sdk_client_proxies`` asks the SDK's own ``websockets`` and ``requests`` resolvers about the
    exact URLs at ``address`` (the verified literal); a proxy that either would use refuses the connect, because it
    could answer for a robot it never reached. ``NO_PROXY`` covering the address is honoured by both. The fix
    names the address to add: for a tunnel that is its local end, ``127.0.0.1``, which a proxy would carry too.

    The asymmetry with ``utils/http.py`` is intended: Maxim's own httpx clients never send a loopback request through
    a proxy (``_Client``), but the SDK's two clients have their own resolvers, so a loopback daemon behind a proxy is
    still refused here (fail-closed).
    """
    port = reachy_probe.DAEMON_PORT
    found = maxim_http.sdk_client_proxies(f"ws://{address}:{port}/ws/sdk", f"http://{address}:{port}/")
    if found.direct:
        return None
    if found.proxied:
        return DeviceLocalRefused(
            f"the robot connection at {address} would go through a proxy ({'; '.join(found.proxied)}): a pinned "
            f"connect is refused, since a proxy could answer for a robot it never reached. Add NO_PROXY={address} "
            "(and no_proxy) for robot runs"
        )
    return DeviceLocalRefused(
        f"could not ask the SDK's clients whether they would proxy {address} ({'; '.join(found.unanswered)}): a "
        "pinned connect is refused rather than assume they dial direct. Check the reachy extra's install "
        "(pip install 'pymaxim[reachy]')"
    )


def media_proxy_reason() -> str | None:
    """Why media must be off for a pinned connect because of proxies, or ``None`` (§4.2, adversarial delta-4 R4-2).

    The media backend opens clients that cannot be asked (GStreamer's Rust ``webrtcsrc`` signaller), so media is
    allowed only when NO proxy is configured anywhere (``utils/http.py::configured_proxies``), whatever ``NO_PROXY``
    says. The control connection is guarded separately, per URL, by :func:`proxy_refusal`.
    """
    proxies = maxim_http.configured_proxies()
    return f"a proxy is configured ({', '.join(proxies)})" if proxies else None


def transport_error(outcome: reachy_probe.ProbeOutcome, *, label: str) -> DeviceConnectRefused | None:
    """``probe.transport_refusal`` as the typed error to raise, or ``None``: the local SDK's era or minor drift
    against a daemon whose status was read is :class:`DeviceConfigRefused` (a setting, not a flaky robot; review
    DA2/DE6), and a missing or pre-1.5 local SDK its :class:`DeviceLocalRefused` subset (no robot could pass it;
    #1806 PR 3); anything else, an unreadable daemon version included (the daemon's side; review D2E2), is
    :class:`DeviceUnreachable`. ``label`` starts the message (``pinned robot 'x'``). Shared by
    :func:`pinned_refusal` and :func:`read_identity`."""
    transport = reachy_probe.transport_refusal(outcome)
    if transport is None:
        return None
    if outcome.status_read and outcome.era in ("era_mismatch", "minor_drift", "sdk_missing"):
        version = outcome.version or "<the daemon's version>"
        # no local SDK, or one before the 1.5 pivot, refuses every robot; any other mismatch depends on whichever
        # daemon answered (reviews DX-1, EX2-4)
        local = outcome.era == "sdk_missing" or reachy_probe.sdk_pre_pivot(outcome.sdk_version)
        refused = DeviceLocalRefused if local else DeviceConfigRefused
        return refused(f'{label}: {transport}; install the matching SDK: pip install "reachy_mini=={version}"')
    return DeviceUnreachable(f"{label}: {transport}")


def pinned_refusal(
    outcome: reachy_probe.ProbeOutcome, pin: DevicePin, *, local_link: bool, robot_id: str
) -> DeviceConnectRefused | None:
    """Why a pinned connect must not go on from this REST probe, as the typed error to raise, or ``None``.

    The ONE preflight reading for a pinned entry (review A5/W2): ``ReachyMiniController`` raises what this returns
    at §4.3 step 1, and ``maxim doctor`` renders it as a fail row, so doctor never reports ``ok`` for a pinned robot
    the run refuses. In order: the transport (``DeviceUnreachable``, retryable; the local SDK's era or minor drift
    is ``DeviceConfigRefused``, a missing or pre-1.5 local SDK ``DeviceLocalRefused``), the identity
    (``probe.IDENTITY_FAILURE_ERRORS``), then the dial hygiene (``DeviceConfigRefused``).
    """
    transport = transport_error(outcome, label=f"pinned robot {robot_id!r}")
    if transport is not None:
        return transport
    failure = reachy_probe.identity_failure(outcome, pin)
    if failure is not None:
        return reachy_probe.IDENTITY_FAILURE_ERRORS[failure[0]](f"pinned robot {robot_id!r}: {failure[1]}")
    hygiene = dial_address_refusal(outcome.address, local_link=local_link)
    if hygiene is not None:
        return DeviceConfigRefused(f"pinned robot {robot_id!r}: {hygiene}")
    return None


def read_identity(
    dial: reachy_probe.DialTarget,
    *,
    local_link: bool,
    robot_id: str,
    timeout: float,
    allow_unreported: bool = False,
    media_backend: str = "default",
) -> reachy_probe.ProbeOutcome:
    """The daemon at ``dial`` as an identity to SAVE (``maxim device add``/``repin``, #1806 PR 2-ii, §4.2).

    Read only over REST at the literal being written (``probe_daemon``: resolved once to IPv4, the status read
    direct, never through a proxy); the mDNS TXT ``unit_id`` is never used. Nothing is saved that a pinned connect to
    it would refuse: the reported id is judged as the prospective pin by the connect's own :func:`pinned_refusal`
    (transport, identity, dial hygiene), then :func:`proxy_refusal`, and for a ``localhost_only`` entry
    :func:`onboard_media` with its ``media_backend``. Ahead of that, two causes get a message and fix that suit a
    command that READS an id (the connect's assume a pin already exists): a simulator
    (:class:`DeviceIdentityMismatch`) and no ``hardware_id`` (:class:`DeviceIdentityUnreported`, unless
    ``allow_unreported``, ``add --unpinned``: then only the transport, the backend, the dial hygiene and the proxy
    are checked, since there is no pin to judge). An id that is not 16 lowercase hex is a mismatch.
    """
    outcome = reachy_probe.probe_daemon(
        dial.target, deadline_s=min(timeout, 5.0), explicit_host=dial.explicit_host and not local_link
    )
    label = f"robot {robot_id!r}"
    refused: DeviceConnectRefused | None = transport_error(outcome, label=label)
    if refused is None:
        simulated = reachy_probe.simulation_reason(outcome)
        if simulated is not None:
            refused = DeviceIdentityMismatch(f"{label}: {simulated}; only a hardware daemon's id is saved")
            refused.fix_hint = "Point it at the robot's own daemon (not a simulator), then run the command again."
    if refused is None and outcome.hardware_id is None:
        if not allow_unreported:
            refused = DeviceIdentityUnreported(
                f"{label}: the daemon at {outcome.address}:{outcome.port} reports no hardware_id, so there is no "
                "identity to save"
            )
            refused.fix_hint = (
                "The id is null off Linux and on older daemons: update the robot's daemon, or add the robot without "
                "an identity check (`maxim device add <name> <host> --unpinned`)."
            )
        else:
            hygiene = dial_address_refusal(outcome.address, local_link=local_link)
            refused = DeviceConfigRefused(f"{label}: {hygiene}") if hygiene is not None else None
    elif refused is None:
        try:
            pin = DevicePin(outcome.hardware_id)
        except ValueError:
            refused = DeviceIdentityMismatch(
                f"{label}: the daemon reports hardware_id {outcome.hardware_id!r}, which is not 16 lowercase hex "
                "characters; nothing is saved"
            )
            refused.fix_hint = (
                "Check that this address reaches a Reachy Mini daemon; its hardware_id is 16 lowercase hex characters."
            )
        else:
            refused = pinned_refusal(outcome, pin, local_link=local_link, robot_id=robot_id)
            if refused is None and local_link:
                refused = onboard_media(pin, media_backend)[1]
    if refused is None:
        refused = proxy_refusal(str(outcome.address))
    if refused is not None:
        raise refused
    return outcome


def first_candidate(*, host: object, hostname: object, local_link: bool, robot_id: str) -> reachy_probe.DialTarget:
    """A pinned entry's first §4.2 candidate: 127.0.0.1 over a local link (a tunnel or ``localhost_only``), else
    ``host:``, else ``hostname:`` (``probe.dial_target``). Neither is :class:`DeviceConfigRefused`: the daemon name
    never chooses where a pinned robot is looked for. The controller (after it starts any tunnel) and
    ``maxim.devices.resolve`` share it (#1806 PR 1d-ii review A3)."""
    if local_link:
        return reachy_probe.DialTarget(LOOPBACK, False)
    dial = reachy_probe.dial_target(host=host, hostname=hostname, daemon_name=None, pinned=True)
    if dial is None:
        raise DeviceConfigRefused(
            f"pinned robot {robot_id!r} has no address: add host: <robot-ip> (or hostname:) to its robots.yaml entry, "
            f"or `maxim device repin {robot_id} <robot-ip>`. "
            "A pinned entry is never looked for at a <name>.local derived from its daemon name."
        )
    return dial


def unpinned_first_candidate(
    *, host: object, hostname: object, daemon_name: object, local_link: bool
) -> reachy_probe.DialTarget | None:
    """An UNPINNED entry's one address: 127.0.0.1 over ``localhost_only``, else ``host:``, else ``hostname:``, else
    ``<daemon name>.local`` (``probe.dial_target``), or ``None``. Shared by the controller's unpinned pre-check and
    ``maxim.devices.resolve`` (#1806 PR 1d-ii delta review N-D1)."""
    if local_link:
        return reachy_probe.DialTarget(LOOPBACK, False)
    return reachy_probe.dial_target(host=host, hostname=hostname, daemon_name=daemon_name, pinned=False)


def onboard_media(pin: DevicePin, media_backend: str) -> tuple[bool, DeviceConfigRefused | None]:
    """For a pinned ``localhost_only`` entry: ``(proven onboard, refusal)`` (§4.2 media allowlist, §4.3 step 1, G2).

    Only the onboard proof (:func:`onboard_proven`) lets a LOCAL media backend read this host's camera; without it a
    ``localhost_only`` entry is a tunnel and LOCAL is refused. A static check that dials nothing, shared by the
    controller and ``maxim.devices.resolve`` (#1806 PR 1d-ii review W1)."""
    from maxim.hardware.config import REACHY_LOCAL_MEDIA

    proven = onboard_proven(pin)
    if not proven and media_backend in REACHY_LOCAL_MEDIA:
        return proven, DeviceConfigRefused(
            f"media_backend {media_backend!r} reads THIS host's camera, and this host is not provably the robot "
            f"pinned {pin} (its local hardware_id differs): a localhost_only entry without that proof is a tunnel. "
            "Use media_backend: default or no_media"
        )
    return proven, None


def pinned_probe(
    pin: DevicePin, dial: reachy_probe.DialTarget, *, local_link: bool, robot_id: str, timeout: float
) -> reachy_probe.ProbeOutcome:
    """§4.3 step 1: the REST pre-filter at ``dial``, before any ``ReachyMini(``. Raises; nothing is touched.

    The probe resolves the target once to an IPv4 literal, and :func:`pinned_refusal` (transport, identity, dial
    hygiene; the reading doctor shares) must return ``None``.
    """
    outcome = reachy_probe.probe_daemon(
        dial.target, deadline_s=min(timeout, 5.0), explicit_host=dial.explicit_host and not local_link
    )
    refused = pinned_refusal(outcome, pin, local_link=local_link, robot_id=robot_id)
    if refused is not None:
        raise refused
    return outcome


def probe_candidates(
    pin: DevicePin,
    dial: reachy_probe.DialTarget,
    *,
    local_link: bool,
    robot_id: str,
    timeout: float,
    first: reachy_probe.ProbeOutcome | None = None,
    quiet: bool = False,
) -> reachy_probe.ProbeOutcome:
    """§4.2's candidates in order: ``host:``/``hostname:``, then the identity's last verified address.

    The second candidate (``device_state.json``) is tried only when the first is UNREACHABLE; an identity,
    sim-flag or config refusal at the first is final (D6), so a robot that answers as someone else is never
    routed around. A tunnel or ``localhost_only`` link has no second candidate. A cached address passes the
    same REST pre-filter, and later the same session re-check, as any other. When both fail, the error names
    each candidate and why it failed. Reads the cache, never writes it: only a session-verified connect records.
    ``first`` is a probe of ``dial`` the caller already took (doctor), judged instead of probing it again;
    ``quiet`` logs the fallback at DEBUG (doctor reports it in its row instead).
    """
    try:
        if first is None:
            return pinned_probe(pin, dial, local_link=local_link, robot_id=robot_id, timeout=timeout)
        refused = pinned_refusal(first, pin, local_link=local_link, robot_id=robot_id)
        if refused is not None:
            raise refused
        return first
    except DeviceUnreachable as first_error:
        cached = None if local_link else device_state.last_good_address(pin)
        if cached is None or cached == dial.target:
            raise
        logger.log(
            logging.DEBUG if quiet else logging.WARNING,
            "Pinned robot %s unreachable at %s (%s); trying its last verified address %s",
            robot_id,
            dial.target,
            first_error,
            cached,
        )
        try:
            return pinned_probe(
                pin, reachy_probe.DialTarget(cached, False), local_link=False, robot_id=robot_id, timeout=timeout
            )
        except DeviceUnreachable as second:
            raise DeviceUnreachable(
                f"pinned robot {robot_id!r}: {dial.target}: {first_error}; last verified address {cached}: {second}"
            ) from second
        except DeviceConnectRefused:
            # An identity, sim-flag or config refusal at the cached address stays typed: §4.5 never retries an
            # identity failure, and a config refusal keeps its exit code and fix hint (review 1d-i E1).
            logger.log(
                logging.DEBUG if quiet else logging.ERROR,
                "Pinned robot %s: %s was unreachable (%s), and its last verified address %s refused",
                robot_id,
                dial.target,
                first_error,
                cached,
            )
            raise


def same_daemon(session: reachy_probe.ProbeOutcome, rest: reachy_probe.ProbeOutcome) -> bool:
    """Whether a session that reported NO identity is plausibly the daemon REST verified (§4.3 step 3, D2).

    Its own ``version``, ``wlan_ip`` and ``state`` must equal REST's. A split at one IP (an IP conflict, an ARP flap)
    with equal fields stays a stated residual.
    """
    return (session.version, session.wlan_ip, session.state) == (rest.version, rest.wlan_ip, rest.state)


__all__ = [
    "LOOPBACK",
    "dial_address_refusal",
    "first_candidate",
    "unpinned_first_candidate",
    "onboard_media",
    "onboard_proven",
    "media_proxy_reason",
    "pinned_probe",
    "pinned_refusal",
    "probe_candidates",
    "proxy_refusal",
    "read_identity",
    "same_daemon",
    "session_outcome",
    "transport_error",
]
