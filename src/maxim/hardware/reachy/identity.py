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
"""

from __future__ import annotations

import ipaddress
import logging
from typing import Any

from maxim.exceptions import DeviceConfigRefused, DeviceConnectRefused, DeviceUnreachable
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


def proxy_refusal(address: str) -> DeviceConfigRefused | None:
    """The control-path proxy rule (#1806 PR 1b-ii, §4.2), or ``None``: both SDK control clients must dial direct.

    ``utils/http.py::sdk_client_proxies`` asks the SDK's own ``websockets`` and ``requests`` resolvers about the
    exact URLs at ``address`` (the verified literal); a proxy that either would use refuses the connect, because it
    could answer for a robot it never reached. ``NO_PROXY`` covering the address is honoured by both. The fix
    names the address to add: for a tunnel that is its local end, ``127.0.0.1``, which a proxy would carry too.
    """
    port = reachy_probe.DAEMON_PORT
    found = maxim_http.sdk_client_proxies(f"ws://{address}:{port}/ws/sdk", f"http://{address}:{port}/")
    if found.direct:
        return None
    if found.proxied:
        return DeviceConfigRefused(
            f"the robot connection at {address} would go through a proxy ({'; '.join(found.proxied)}): a pinned "
            f"connect is refused, since a proxy could answer for a robot it never reached. Add NO_PROXY={address} "
            "(and no_proxy) for robot runs"
        )
    return DeviceConfigRefused(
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


def pinned_refusal(
    outcome: reachy_probe.ProbeOutcome, pin: DevicePin, *, local_link: bool, robot_id: str
) -> DeviceConnectRefused | None:
    """Why a pinned connect must not go on from this REST probe, as the typed error to raise, or ``None``.

    The ONE preflight reading for a pinned entry (review A5/W2): ``ReachyMiniController`` raises what this returns
    at §4.3 step 1, and ``maxim doctor`` renders it as a fail row, so doctor never reports ``ok`` for a pinned robot
    the run refuses. In order: the transport (``DeviceUnreachable``, retryable; the local SDK's era or minor drift
    is ``DeviceConfigRefused``), the identity (``probe.IDENTITY_FAILURE_ERRORS``), then the dial hygiene
    (``DeviceConfigRefused``).
    """
    transport = reachy_probe.transport_refusal(outcome)
    if transport is not None:
        if outcome.status_read and outcome.era in ("era_mismatch", "minor_drift", "sdk_missing"):
            # the local SDK against the daemon's version is a setting, not a flaky robot (review DA2/DE6); an unreadable
            # daemon version ("unknown") is the daemon's side and stays DeviceUnreachable (review D2E2)
            version = outcome.version or "<the daemon's version>"
            return DeviceConfigRefused(
                f'pinned robot {robot_id!r}: {transport}; install the matching SDK: pip install "reachy_mini=={version}"'
            )
        return DeviceUnreachable(f"pinned robot {robot_id!r}: {transport}")
    failure = reachy_probe.identity_failure(outcome, pin)
    if failure is not None:
        return reachy_probe.IDENTITY_FAILURE_ERRORS[failure[0]](f"pinned robot {robot_id!r}: {failure[1]}")
    hygiene = dial_address_refusal(outcome.address, local_link=local_link)
    if hygiene is not None:
        return DeviceConfigRefused(f"pinned robot {robot_id!r}: {hygiene}")
    return None


def same_daemon(session: reachy_probe.ProbeOutcome, rest: reachy_probe.ProbeOutcome) -> bool:
    """Whether a session that reported NO identity is plausibly the daemon REST verified (§4.3 step 3, D2).

    Its own ``version``, ``wlan_ip`` and ``state`` must equal REST's. A split at one IP (an IP conflict, an ARP flap)
    with equal fields stays a stated residual.
    """
    return (session.version, session.wlan_ip, session.state) == (rest.version, rest.wlan_ip, rest.state)


__all__ = [
    "LOOPBACK",
    "dial_address_refusal",
    "onboard_proven",
    "media_proxy_reason",
    "pinned_refusal",
    "proxy_refusal",
    "same_daemon",
    "session_outcome",
]
