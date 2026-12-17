"""The read verbs and the session verb of ``maxim.devices`` (#1806 PR 1d-ii, approach note §3b).

Each rides the one existing rule rather than restating it:

- which entry a name means: ``hardware/config.py::select_robot`` with an explicit name, the strict surface (§3.1):
  an exact entry id, ``--unpinned``/``unpinned=True`` for an unpinned entry, and never a guessed ``<name>.local``;
- where a pinned robot is looked for: ``hardware/reachy/identity.py::probe_candidates`` (§4.2), the walk the
  controller's §4.3 step 1 uses;
- what ``check`` reports: doctor's per-robot rows (``doctor/checks.py::check_robot_entries``), REST/TCP only;
- how a controller is opened: ``hardware/config.py::resolve_robot_connection`` + ``RobotRegistry.connect_robot``
  with the entry's pin, the live run's own composition.

Nothing here writes robots.yaml or ``device_state.json``: only a session-verified connect records an address.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal

from maxim.exceptions import (
    DeviceAddressless,
    DeviceConfigRefused,
    DeviceConnectRefused,
    DeviceLocalRefused,
    DeviceNotFound,
    DeviceUnreachable,
)
from maxim.hardware.config import RobotConfig, RobotRequest, load_robots_config, select_robot
from maxim.hardware.devices_types import DeviceEntry, LaunchPlan, ResolvedDevice

if TYPE_CHECKING:
    from maxim.api import DiagnosticReport
    from maxim.hardware.controller import RobotController
    from maxim.hardware.reachy.discovery import DiscoveryReport
    from maxim.hardware.reachy.probe import ProbeOutcome

logger = logging.getLogger(__name__)

SOURCE = "maxim.devices"  # the selection source the strict-surface refusals name
_RESOLVE_TIMEOUT_S = 5.0
_DISCOVER_TIMEOUT_S = 5.0
VERIFY_MAX = 4  # discovered addresses read over REST per relocate or host-less add; more is refused, never sampled
_CONNECT_TIMEOUT_S = 30.0  # $MAXIM_ROBOT_TIMEOUT overrides this default, never an explicit timeout=


def entries() -> tuple[DeviceEntry, ...]:
    """Every robots.yaml entry, in file order. Raises :class:`~maxim.exceptions.RobotsConfigError` for a broken file."""
    return tuple(DeviceEntry.from_robot_config(r) for r in load_robots_config().robots)


def get(name: str) -> DeviceEntry:
    """The entry named exactly ``name``, or :class:`~maxim.exceptions.DeviceNotFound` (no primary fallback)."""
    return DeviceEntry.from_robot_config(_entry(name))


def _selected(entry: RobotConfig | None, name: str) -> RobotConfig:
    """An explicit selection's entry: ``select_robot`` lands on one or raises, so ``None`` is a broken invariant."""
    if entry is None:
        raise DeviceNotFound(f"{SOURCE}: the selection for {name!r} returned no entry")
    return entry


def _entry(name: str) -> RobotConfig:
    robots = load_robots_config()
    entry = robots.get(name) if name else None
    if entry is None:
        known = ", ".join(sorted(r.robot_id for r in robots.robots)) or "none"
        raise DeviceNotFound(f"no robots.yaml entry is named {name!r} (entries: {known})")
    return entry


def bare_run_entry() -> tuple[str | None, str | None]:
    """What a run with no robot named would select in THIS environment: ``(entry name or None, refusal or None)``.

    The live run's own rule (``robot_request`` + ``select_robot``, the request a bare CLI run builds), so ``maxim
    connect`` can say when ``primary:`` is not what such a run uses (#1806 PR 2-i review W1): ``$MAXIM_DEVICE``,
    ``$MAXIM_ROBOT_NAME`` and an entry keyed ``reachy_mini`` all come before the primary. ``(None, None)``: no entry
    (a headless run); ``(None, reason)``: the run would be refused, e.g. in a registry that pins robots.
    """
    from maxim.exceptions import DeviceConnectRefused, RobotsConfigError
    from maxim.hardware.config import robot_request

    try:
        selection = select_robot(load_robots_config(), robot_request(log=logger))
    except (DeviceConnectRefused, RobotsConfigError) as e:
        return None, str(e)
    return (selection.entry.robot_id if selection.entry is not None else None), None


def resolve(name: str, *, unpinned: bool = False, timeout: float = _RESOLVE_TIMEOUT_S) -> ResolvedDevice:
    """Find and verify ``name`` over REST without connecting; changes nothing (§3b, §4.2).

    A pinned entry is probed at ``host:``/``hostname:``, then at its last verified address, and must report its pin
    with the simulation flags off, at a dial-clean address with no proxy in the way; a pinned ``localhost_only``
    entry must also pass the onboard media rule, and a pinned non-Reachy entry needs a type that takes the pin (the
    connect's own refusals). An unpinned entry needs ``unpinned=True`` and is only checked for reachability (a
    resolvable name and an open daemon port), as the unpinned connect's pre-check is; an IPv6 ``host:`` is dialled as
    given and not probed. A ``tunnel:`` entry is not probed (a read verb never opens the SSH tunnel). Refused while
    the offline latch is up. Raises a typed :class:`~maxim.exceptions.DeviceConnectRefused`: ``DeviceNotFound``,
    ``DeviceUnpinned``, ``DeviceAddressless``, ``DeviceUnreachable``, ``DeviceConfigRefused`` or an identity error;
    a broken robots.yaml or a pinned type the registry cannot take is :class:`~maxim.exceptions.RobotsConfigError`.
    """
    from maxim.hardware.reachy import identity

    selection = select_robot(load_robots_config(), RobotRequest(device=name, device_source=SOURCE, unpinned=unpinned))
    entry = DeviceEntry.from_robot_config(_selected(selection.entry, name))
    if entry.robot_type != "reachy_mini":
        _refuse_unpinnable_type(entry)
        return ResolvedDevice(entry=entry, via="not_probed")
    if entry.link == "tunnel":
        return ResolvedDevice(entry=entry, via="tunnel")
    _refuse_offline(entry.name)
    local_link = entry.link == "localhost_only"
    if not entry.pin.is_pinned:
        return _resolve_unpinned(entry, local_link=local_link, timeout=timeout)
    if local_link:
        _proven, refused = identity.onboard_media(entry.pin, str(entry.config.get("media_backend", "default")))
        if refused is not None:
            raise refused
    dial = identity.first_candidate(
        host=entry.host, hostname=entry.hostname, local_link=local_link, robot_id=entry.name
    )
    outcome = identity.probe_candidates(entry.pin, dial, local_link=local_link, robot_id=entry.name, timeout=timeout)
    proxy = identity.proxy_refusal(str(outcome.address))
    if proxy is not None:
        raise proxy
    via = "local" if local_link else ("host" if outcome.target == dial.target else "cache")
    return ResolvedDevice(entry=entry, via=via, address=outcome.address, verified=True, outcome=outcome)


def _resolve_unpinned(entry: DeviceEntry, *, local_link: bool, timeout: float) -> ResolvedDevice:
    """Reachability only, as ``ReachyMiniController._precheck_daemon`` (review W3): unreachable is refused; era
    drift, an unreadable status or a non-running daemon are reported in ``outcome``, not refused."""
    from maxim.hardware.reachy import identity, probe

    dial = identity.unpinned_first_candidate(
        host=entry.host, hostname=entry.hostname, daemon_name=entry.daemon_name, local_link=local_link
    )
    if dial is None:  # select_robot already refuses an addressless unpinned entry; the type stays the same
        raise DeviceAddressless(f"robots.yaml entry {entry.name!r} has no address")
    outcome = probe.probe_daemon(
        dial.target, deadline_s=min(timeout, 5.0), explicit_host=dial.explicit_host and not local_link
    )
    via = "local" if local_link else "unpinned"
    if probe.connects_as_given(outcome):  # an IPv6 host: is dialled as typed and never probed
        return ResolvedDevice(entry=entry, via=via, outcome=outcome)
    if not outcome.reachable:
        raise DeviceUnreachable(f"robot {entry.name!r}: {probe.transport_refusal(outcome)}")
    return ResolvedDevice(entry=entry, via=via, address=outcome.address, outcome=outcome)


def _refuse_unpinnable_type(entry: DeviceEntry) -> None:
    """A pinned non-Reachy entry whose type cannot verify the pin is the connect's refusal here too (review W4),
    asked of the same registry ``open_controller`` connects through (plugins, then the built-ins over them)."""
    if not entry.pin.is_pinned:
        return
    refused = _registry().pinned_type_refusal(entry.robot_type, entry.pin, entry.name)
    if refused is not None:
        raise refused


def _registry() -> Any:
    """The process's ``RobotRegistry`` with plugins discovered and the built-ins registered over them (D18), as
    ``api._discover_robot_plugins`` sets it up for a run."""
    from maxim.hardware.registry import RobotRegistry

    registry = RobotRegistry()
    registry.discover_plugins()
    registry.register_builtin_types()
    return registry


def _refuse_offline(name: str) -> None:
    from maxim import _offline

    if _offline.is_offline():
        raise DeviceUnreachable(f"robot {name!r}: refused (offline): resolving a robot needs the network")


def _refuse_offline_booked(name: str, site: str) -> None:
    """While the offline latch is up: :class:`~maxim.exceptions.DeviceUnreachable` chained from the latch's booked
    ``OfflineRefusal`` (a census site, ``tests/integration/test_offline_latch.py``)."""
    from maxim import _offline

    try:
        _offline.refuse_if_offline(site, name)
    except _offline.OfflineRefusal as e:
        raise DeviceUnreachable(f"robot {name!r}: refused (offline): {site} needs the network") from e


def discover(timeout: float = _DISCOVER_TIMEOUT_S) -> DiscoveryReport:
    """Browse the LAN for Reachy Mini daemons over mDNS; changes nothing and verifies nothing (#1806 PR 3, §3d).

    Bounded while it runs (owner D31, D35): at most 16 advertised names, one resolve deadline, only private
    addresses (RFC 1918 or CGNAT), and a TCP check of the daemon port on at most 16 of them; the advertised port is
    never dialled and no ``ReachyMini`` is opened. Everything in the report is advertised, not verified: its names
    and TXT values are :class:`~maxim.hardware.reachy.discovery.Advertised` (they print as ``<advertised>``), a
    ``claimed_id`` is only a claim, and ``truncated`` says something was cut. ``timeout`` (seconds, in (0, 30]) is
    the browse; the resolves end 8 s after it. Raises :class:`~maxim.exceptions.DiscoveryUnavailable` while the
    offline latch is up, when no browser can run here, or when the network refuses mDNS, and ``ValueError`` for a
    bad timeout; a broken robots.yaml (read for the "claims" labels) is :class:`~maxim.exceptions.RobotsConfigError`.
    """
    from maxim.hardware.reachy import discovery

    discovery.refuse_if_offline("before the browse")
    discovery.validate_timeout(timeout)
    pins = {str(e.pin): e.name for e in entries() if e.pin.is_pinned}
    return discovery.discover(timeout, pins=pins)


def read_candidates(
    addresses: Sequence[str], *, robot_id: str, timeout: float, allow_unreported: bool = False
) -> tuple[list[ProbeOutcome], list[tuple[str, str]]]:
    """Each discovered address read over REST as an identity to save (``identity.read_identity``: the connect's own
    refusals), for ``relocate`` and ``maxim device add <name>`` with no host (#1806 PR 3, §3d step 4).

    Returns the outcomes that passed and, for each refused address, ``(address, exception class name)``. Only the
    class name is kept: a refusal's message and hint can embed daemon text, so the handler never reads them (an AST
    guard pins its shape, ``tests/unit/test_1806_pr3_relocate.py``). An ``OfflineRefusal`` (a ``RuntimeError``)
    propagates. The caller bounds ``addresses`` (:data:`VERIFY_MAX`).
    """
    from maxim.hardware.reachy import identity, probe

    failures = []
    outcomes: list[ProbeOutcome] = []
    for addr in addresses:
        try:
            outcome = identity.read_identity(
                probe.DialTarget(addr, True),
                local_link=False,
                robot_id=robot_id,
                timeout=timeout,
                allow_unreported=allow_unreported,
            )
        except DeviceConnectRefused as e:
            failures.append((addr, type(e).__name__))
            continue
        outcomes.append(outcome)
    for addr, cls in failures:
        logger.info("%s: %s refused (%s)", robot_id, addr, cls)
    return outcomes, failures


RefusalKind = Literal["local", "config"]


def _class_names(cls: type[Exception]) -> set[str]:
    """``cls`` and every subclass, by name: the handler records only class names (review DA2-6)."""
    names, stack = {cls.__name__}, [cls]
    while stack:
        for sub in stack.pop().__subclasses__():
            names.add(sub.__name__)
            stack.append(sub)
    return names


def refusal_kind(
    failures: Sequence[tuple[str, str]], *, answered: bool, current: tuple[str, str] | None = None
) -> RefusalKind | None:
    """When no address verified the id: the local cause that makes "check network or DHCP" the wrong verdict, else
    ``None``. The one rule ``relocate`` and the host-less ``add`` share (reviews WI-2, DX-1, EX2-1, EX3-1, EX4-1).

    ``failures`` are the candidates' refusals, ``answered`` whether any daemon answered without one, ``current``
    ``relocate``'s step-2 refusal at the entry's own address. Every ``DeviceConfigRefused`` is raised by
    ``read_identity`` before it compares the id (a version mismatch, or the proxy rule after the status read), so
    the pinned robot may be the daemon refused there:

    - ``"config"``: any refusal was a version-like ``DeviceConfigRefused`` (not a ``DeviceLocalRefused``);
    - ``"local"``: otherwise, every candidate was refused with ``DeviceLocalRefused`` and nothing else answered;
    - ``"config"``: otherwise, any refusal was local (a proxy may hide the pin among other outcomes);
    - ``None``: no refusal could hide the pin.
    """
    every = {cls for _, cls in failures} | ({current[1]} if current else set())
    candidates = {cls for _, cls in failures}
    local = _class_names(DeviceLocalRefused)
    if every & (_class_names(DeviceConfigRefused) - local):
        return "config"
    if candidates and candidates <= local and not answered:
        return "local"
    if every & local:
        return "config"
    return None


def robots_by_id(outcomes: Sequence[ProbeOutcome]) -> dict[str, dict[str, list[str]]]:
    """``hardware_id`` -> one robot per key -> its verified addresses. Addresses that report the same id and the same
    REST ``wlan_ip`` are one robot (keyed by that ``wlan_ip``; with none reported, each address is its own robot).
    Outcomes with no id are left out."""
    robots: dict[str, dict[str, list[str]]] = {}
    for outcome in outcomes:
        if outcome.hardware_id is None:
            continue
        address = str(outcome.address)
        robots.setdefault(str(outcome.hardware_id), {}).setdefault(outcome.wlan_ip or address, []).append(address)
    return robots


def robot_literal(key: str, addresses: Sequence[str]) -> str:
    """The literal to save for one robot: its ``wlan_ip`` when that address was itself verified, else the first
    verified address (an unverified ``wlan_ip`` is never saved, §3d)."""
    return key if key in addresses else addresses[0]


def check(name: str | None = None) -> DiagnosticReport:
    """Layered REST/TCP diagnosis of one entry, or of every entry; never actuates and never opens a tunnel (§4.4).

    The rows are doctor's (``maxim doctor``'s robot section), so the two never disagree. An unknown ``name`` raises
    :class:`~maxim.exceptions.DeviceNotFound`. A broken robots.yaml is doctor's warn row without a name, and raises
    with one (``maxim device check`` exits 2 for it either way).
    """
    from maxim.api import DiagnosticReport
    from maxim.doctor.checks import check_robot_entries, check_robot_reachable
    from maxim.doctor.platform_detect import detect_platform

    info = detect_platform()
    rows = check_robot_reachable(info) if name is None else check_robot_entries(info, [_entry(name)])
    return DiagnosticReport(platform=info, sections=[("Robots", rows)])  # doctor's section label


def open_controller(
    name: str, *, unpinned: bool = False, timeout: float | None = None, media_required: bool = False
) -> RobotController:
    """A live, connected controller for ``name`` through ``RobotRegistry`` and the entry's pin (§3b, §4.3).

    A session verb with daemon side effects: it opens an SDK session, turns automatic body yaw off and may release
    the daemon's camera. A pinned entry connects only to the robot it pins (the session's own identity is checked).
    It registers under the entry's name, so a second call reuses the verified controller; the caller disconnects it
    with ``RobotRegistry().disconnect_robot(name)``. Media is best effort by default: a connect that has to drop the
    camera still connects (a WARNING says so); ``media_required=True`` requires a live camera at connect instead, or
    raises :class:`~maxim.exceptions.DeviceMediaUnavailable` (#1806 PR 2b-i, §3a). ``timeout`` is the
    connect timeout in seconds; when omitted, ``$MAXIM_ROBOT_TIMEOUT`` or 30 s (a malformed variable raises
    :class:`~maxim.exceptions.InvalidConfigError`). Raises a typed :class:`~maxim.exceptions.DeviceConnectRefused`,
    never returns ``None`` (D13').
    """
    from maxim.hardware.config import resolve_robot_connection, robot_connect_timeout

    request = RobotRequest(device=name, device_source=SOURCE, unpinned=unpinned)
    selection, robot_type, connect_config = resolve_robot_connection(request, "default", log=logger)
    pin = _selected(selection.entry, name).hardware_id
    if not media_required:
        logger.warning(
            "maxim.devices.open_controller(%r) opens a daemon session (automatic body yaw off; the camera may be "
            "released); media is not required, so a connect without the camera still succeeds",
            name,
        )
    registry = _registry()
    controller = registry.connect_robot(
        robot_id=selection.robot_id,
        robot_type=robot_type,
        config=connect_config,
        timeout=timeout if timeout is not None else robot_connect_timeout(_CONNECT_TIMEOUT_S),
        expected_identity=pin,
        media_required=media_required,
    )
    if controller is None:
        raise DeviceUnreachable(f"robot {name!r} did not connect ({SOURCE}.open_controller); see the log above")
    return controller


def plan_launch(
    name: str,
    *,
    mode: str | None = None,
    operational_mode: str | None = None,
    llm: str | None = None,
    interactive: bool | None = None,
    unpinned: bool = False,
    no_media: bool = False,
    pinned_llm: tuple[str, str] | None = None,
    timeout: float = _RESOLVE_TIMEOUT_S,
) -> LaunchPlan:
    """What ``maxim embody <name>`` would launch, checked before anything moves (#1806 PR 2b-ii, approach note §3a).

    Resolves and verifies ``name`` as :func:`resolve` does (strict: an unpinned entry needs ``unpinned=True``), then
    runs the preflight over REST/TCP only, with no SDK session and no tunnel: an unreachable daemon, an era or minor-
    version mismatch, a daemon not ``running`` or an unreadable status is refused for any entry (an identity
    mismatch or a simulated daemon is already refused for a pinned one). The run mode is ``mode``, else the entry's
    ``launch.mode``, else ``exploration``, and must be an embodied run mode (``agentic`` never opens the robot);
    ``operational_mode`` is the typed grant, else what the run mode implies. Unless ``no_media=True`` the launch
    carries the camera requirement (owner D30): a perception mode requires a live camera at connect, and a ``sleep``,
    ``train`` or ``reflection`` run carries it into a later switch to one (D28). The plan's warnings flag what would
    refuse or degrade it, but the connect is the enforcement point (a tunnel entry, or a later ``wlan_ip`` change, is
    only seen there).
    The LLM is ``llm``, else the entry's ``launch.llm``, else ``pinned_llm``: the session's own pin and its label
    (``MAXIM_LLM_PROFILE`` or ``maxim config``'s ``llm.profile``), which the caller reads, as ``devices`` may not
    import ``runtime``; the run serves exactly that profile. Any of them the run could not load is refused. With
    none, the plan names no model: the run chooses it at start (a persisted ``--llm``, a leader, a cloud API key or
    this host's hardware), and no reader of that chain without side effects exists yet (#1961).
    Changes nothing. Raises a typed :class:`~maxim.exceptions.DeviceConnectRefused`, or
    :class:`~maxim.exceptions.InvalidConfigError` for a mode this verb cannot launch.
    """
    from maxim.exceptions import InvalidConfigError
    from maxim.modes.definitions import EMBODIED_RUN_MODES, HEAD_STILL_RUN_MODES, OPERATIONAL_MODES, get_mode

    if operational_mode is not None and operational_mode not in OPERATIONAL_MODES:
        raise InvalidConfigError(f"operational mode {operational_mode!r} is not one of {sorted(OPERATIONAL_MODES)}")
    resolved = resolve(name, unpinned=unpinned, timeout=timeout)
    entry = resolved.entry
    launch_mode, mode_source = _launch_value(mode, entry.launch.get("mode"), "exploration")
    if launch_mode not in EMBODIED_RUN_MODES:
        raise InvalidConfigError(
            f"maxim embody launches an embodied run mode {sorted(EMBODIED_RUN_MODES)}, not {launch_mode!r} "
            "(agentic runs the CLI agent loop, which never opens the robot)"
        )
    preflight = _preflight(resolved)
    implied = get_mode(launch_mode)
    chosen_llm, llm_source = _launch_value(llm, entry.launch.get("llm"), None)
    if chosen_llm:
        llm_profile, llm_label = chosen_llm, llm_source
    else:
        llm_profile, llm_label = pinned_llm or (None, "not pinned")
    _refuse_unloadable_llm(llm_profile, _LLM_SOURCE_LABEL.get(llm_label, llm_label))
    chosen_interactive, _ = _launch_value(interactive, entry.launch.get("interactive"), None)
    media_backend = str(entry.config.get("media_backend", "default"))
    media_required = not no_media  # every embody run is strict wherever it perceives, a later live included (D30)
    return LaunchPlan(
        device=resolved,
        mode=str(launch_mode),
        mode_source=mode_source,
        operational_mode=operational_mode or (implied.name if implied is not None else "passive"),
        operational_source="typed" if operational_mode else "run mode",
        head_moves=launch_mode not in HEAD_STILL_RUN_MODES,
        llm=chosen_llm,
        llm_source=llm_label,
        llm_profile=llm_profile,
        llm_cloud=_is_cloud_profile(llm_profile),
        media_backend=media_backend,
        media_required=media_required,
        interactive=chosen_interactive,
        unpinned=unpinned,
        preflight=preflight,
        warnings=_media_warnings(resolved, media_backend, perceives=_perceives(launch_mode), required=media_required),
    )


def _launch_value(typed: Any, saved: Any, default: Any) -> tuple[Any, str]:
    """A launch setting and its source: the typed value, else the entry's ``launch:`` value, else the default."""
    if typed is not None:
        return typed, "typed"
    if saved is not None:
        return saved, "launch:"
    return default, "default"


def _perceives(mode: str) -> bool:
    from maxim.modes.definitions import PERCEPTION_RUN_MODES

    return mode in PERCEPTION_RUN_MODES


def _preflight(resolved: ResolvedDevice) -> str:
    """§3a step 2 on what :func:`resolve` read: refuse a daemon the connect would refuse anyway, else say how far
    it was checked. A pinned entry's identity, simulation flags and transport were already refused by ``resolve``;
    an unpinned entry is refused here for what ``resolve`` only reported (era drift, state, an unreadable status)."""
    from maxim.hardware.reachy import identity, probe

    if resolved.via == "tunnel":
        return "checked at connect (tunnel)"
    outcome = resolved.outcome
    if outcome is None:
        return "not probed"
    if probe.connects_as_given(outcome):
        return "not probed (IPv6 host:, dialled as given)"
    refused = identity.transport_error(outcome, label=f"robot {resolved.entry.name!r}")
    if refused is not None:  # an SDK version drift is DeviceConfigRefused with the pip fix, as at connect
        raise refused
    return "verified" if resolved.verified else "reachable, no identity check"


def _media_warnings(resolved: ResolvedDevice, backend: str, *, perceives: bool, required: bool) -> tuple[str, ...]:
    """The plan block's media advisories (§3a step 2): early, never the enforcement point (the connect is)."""
    warnings = []
    if backend == "no_media" and required:
        when = "the connect will refuse" if perceives else "a switch to live or exploration will refuse"
        warnings.append(
            f"the entry sets media_backend: no_media, so {when} (the camera is required); add --no-media to run "
            "without it"
        )
    elif backend == "no_media" and perceives:
        warnings.append("the entry sets media_backend: no_media: this run perceives without the camera")
    if not perceives:
        return tuple(warnings)
    if resolved.outcome is not None and getattr(resolved.outcome, "media_released", None) is True:
        warnings.append("the daemon reports its media released: another client may hold the camera")
    if resolved.via == "tunnel" and required:
        warnings.append("a tunnel entry's camera is checked only at connect (its wlan_ip must be verified then)")
    return tuple(warnings)


_LLM_SOURCE_LABEL = {"typed": "typed --llm", "launch:": "the entry launch.llm"}


def _refuse_unloadable_llm(profile: str | None, label: str) -> None:
    """A plan LLM the run could not load (``models/language/config.py::llm_profile_refusal``) is refused at plan
    time, not after the plan is shown; ``label`` says where it came from."""
    if not profile:
        return
    from maxim.exceptions import InvalidConfigError
    from maxim.models.language.config import llm_profile_refusal

    why = llm_profile_refusal(profile)
    if why is not None:
        raise InvalidConfigError(f"{label}: {why}")  # the label first: the reason ends in a Fix: command line


def _is_cloud_profile(profile: str | None) -> bool | None:
    """Whether ``profile`` is a cloud model: ``None`` when there is none or it is not registered."""
    if not profile:
        return None
    from maxim.models.language.config import profile_cloud_flag

    return profile_cloud_flag(profile)
