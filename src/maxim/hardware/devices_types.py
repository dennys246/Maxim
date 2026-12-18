"""Value types for the device registry (#1806).

They live in ``hardware/`` so the runtime and ``embodied_runtime`` can import them without importing the
``maxim.devices`` write verbs (approach note §3b). PR 1a ships :class:`DevicePin`, the typed robots.yaml
``hardware_id:`` field. PR 1d-i adds :func:`sanitise_reported`, the one sanitiser for device-reported text (§6);
PR 1d-ii adds :class:`DeviceEntry` (a read-only copy of a robots.yaml entry) and :class:`ResolvedDevice` (what
``maxim.devices.resolve`` verified).
"""

from __future__ import annotations

import copy
import re
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from typing import TYPE_CHECKING, Any, ClassVar

if TYPE_CHECKING:
    from maxim.hardware.config import RobotConfig

# The daemon's ``hardware_id`` (``reachy_mini.utils.hardware_id.get_hardware_id``): 16 lowercase hex characters.
HARDWARE_ID_PATTERN = re.compile(r"[0-9a-f]{16}")

# The literal the writer emits for an entry with no pin (a hand-written legacy file may also omit the key).
UNPINNED_LITERAL = "unpinned"


class _ReadOnlyDict(dict[str, Any]):
    """A dict whose mutators raise, so the shared ``DevicePin.UNPINNED`` cannot leak a write into every entry.

    A ``dict`` subclass rather than ``MappingProxyType`` so ``copy.deepcopy``, ``pickle`` and ``dataclasses.asdict``
    keep working on a ``DevicePin`` and any ``RobotConfig`` holding one (#1806 PR 1a delta review D1). It guards
    against accidental writes only: a deliberate base-class call (``dict.__setitem__(extra, ...)``) still mutates.
    """

    def _refuse(self, *_args: Any, **_kwargs: Any) -> Any:
        raise TypeError("this mapping is read-only (a DevicePin.extra, or a DeviceEntry's config/launch/extra)")

    __setitem__ = __delitem__ = __ior__ = _refuse
    clear = pop = popitem = setdefault = update = _refuse

    def __reduce__(self) -> tuple[type, tuple[dict[str, Any]]]:
        return (type(self), (dict(self),))


# ``_check_extra`` and ``_ReadOnlyDict`` are the CC3 path (a) helpers of the device-registry value types; ``DevicePin``,
# the discovery types (``hardware/reachy/discovery.py``, #1806 PR 3) and ``ProbeOutcome`` use them too (``embodiment/sem.py``
# has its own check).
def _check_extra(owner: Any, extra: Mapping[str, Any]) -> None:
    """CC3 path (a): an ``extra`` key may not name a declared field or a property (a derived value is part of the
    shape too, review PR 3 AR-4/DA-2), so a serialiser that merges ``extra`` can never shadow either."""
    derived = {name for klass in type(owner).__mro__ for name, v in vars(klass).items() if isinstance(v, property)}
    clash = set(extra) & ({f.name for f in fields(owner)} | derived)
    if clash:
        raise ValueError(
            f"{type(owner).__name__}.extra keys collide with declared fields or properties: {sorted(clash)}"
        )


@dataclass(frozen=True)
class DevicePin:
    """A robots.yaml entry's identity pin: the daemon ``hardware_id`` it must report, or none.

    ``DevicePin.UNPINNED`` is the no-pin sentinel; an entry's pin is never ``None``. An unpinned pin matches
    nothing, so a daemon that reports a null id can never pass as any entry (§4.3 step 1). The id is identity,
    not authentication.

    Forward-compat (CC3): path (a), defaults on every field plus an ``extra`` escape hatch excluded from
    equality and hashing; ``extra`` keys may not name a field or a property, and it is read-only.
    """

    hardware_id: str | None = None
    extra: Mapping[str, Any] = field(default_factory=dict, hash=False, compare=False)

    UNPINNED: ClassVar[DevicePin]

    def __post_init__(self) -> None:
        _check_extra(self, self.extra)  # fields and properties (``is_pinned``; review DA2-4)
        # Read-only, so the shared UNPINNED sentinel's extra can never leak a write into every unpinned entry.
        object.__setattr__(self, "extra", _ReadOnlyDict(self.extra))
        if self.hardware_id is not None and (
            not isinstance(self.hardware_id, str) or HARDWARE_ID_PATTERN.fullmatch(self.hardware_id) is None
        ):
            raise ValueError(f"hardware_id must be 16 lowercase hex characters, got {self.hardware_id!r}")

    @property
    def is_pinned(self) -> bool:
        return self.hardware_id is not None

    def matches(self, reported: object) -> bool:
        """True only for a pinned id equal to ``reported``; an unpinned pin matches nothing, ``None`` included."""
        return self.hardware_id is not None and reported == self.hardware_id

    def __str__(self) -> str:
        return self.hardware_id if self.hardware_id is not None else UNPINNED_LITERAL


DevicePin.UNPINNED = DevicePin()


@dataclass(frozen=True)
class DeviceEntry:
    """A robots.yaml entry as ``maxim.devices`` reports it: a read-only COPY, never a view (§3b, architecture N11).

    Built by :meth:`from_robot_config`, the one copying constructor. ``config`` and ``launch`` are deep copies whose
    top level is read-only (the module's read-only dict rather than ``MappingProxyType``, so ``deepcopy``/``pickle``
    keep working, as for :class:`DevicePin`); a nested value can still be mutated, but only in this copy. ``host`` and ``daemon_name`` are ``config.host`` and ``config.robot_name``;
    ``link`` is how the entry reaches its daemon: ``"network"``, ``"localhost_only"`` or ``"tunnel"``.

    Forward-compat (CC3): path (a), defaults on every field plus a read-only ``extra`` escape hatch excluded from
    equality and hashing; ``extra`` keys may not collide with field names.
    """

    name: str = ""
    robot_type: str = ""
    kind: str = "robot"
    primary: bool = False
    pin: DevicePin = field(default_factory=lambda: DevicePin.UNPINNED)
    host: str | None = None
    hostname: str | None = None
    daemon_name: str | None = None
    link: str = "network"
    config: Mapping[str, Any] = field(default_factory=dict, hash=False)
    launch: Mapping[str, Any] = field(default_factory=dict, hash=False)
    extra: Mapping[str, Any] = field(default_factory=dict, hash=False, compare=False)

    def __post_init__(self) -> None:
        _check_extra(self, self.extra)
        for name in ("config", "launch", "extra"):
            object.__setattr__(self, name, _ReadOnlyDict(copy.deepcopy(dict(getattr(self, name)))))

    @classmethod
    def from_robot_config(cls, entry: RobotConfig) -> DeviceEntry:
        """The one copying constructor from a loaded :class:`~maxim.hardware.config.RobotConfig`."""
        config = entry.config
        if config.get("tunnel") is True:
            link = "tunnel"
        elif str(config.get("connection_mode", "")).lower() == "localhost_only":
            link = "localhost_only"
        else:
            link = "network"
        host, daemon_name = config.get("host"), config.get("robot_name")
        return cls(
            name=entry.robot_id,
            robot_type=entry.robot_type,
            kind=entry.kind,
            primary=entry.primary,
            pin=entry.hardware_id,
            host=str(host) if host else None,
            hostname=entry.hostname,
            daemon_name=str(daemon_name) if daemon_name else None,
            link=link,
            config=config,
            launch=entry.launch,
        )


@dataclass(frozen=True)
class ResolvedDevice:
    """What ``maxim.devices.resolve`` found for one entry; it changes nothing (§3b, §4.2).

    ``via`` says how far it got: ``"host"`` or ``"cache"`` (the §4.2 candidate that answered, identity verified over
    REST for a pinned entry), ``"local"`` (a ``localhost_only`` entry at 127.0.0.1), ``"unpinned"`` (reachable, no
    identity to check), ``"tunnel"`` (not probed: a read verb never opens the SSH tunnel, so it is checked at
    connect) or ``"not_probed"`` (a non-Reachy type). ``address`` is the IPv4 literal that answered, ``None`` when
    nothing was dialled. ``verified`` is True only when a pinned identity matched. ``outcome`` is the probe's
    ``ProbeOutcome`` (sanitised daemon text), ``None`` when nothing was dialled. REST is a pre-filter: the check that
    counts is the SDK session's (§4.3), which only ``open_controller`` opens.

    Forward-compat (CC3): path (a), defaults on every field plus a read-only ``extra`` escape hatch excluded from
    equality and hashing.
    """

    entry: DeviceEntry = field(default_factory=DeviceEntry)
    via: str = "not_probed"
    address: str | None = None
    verified: bool = False
    outcome: Any = field(default=None, hash=False, compare=False)
    extra: Mapping[str, Any] = field(default_factory=dict, hash=False, compare=False)

    def __post_init__(self) -> None:
        _check_extra(self, self.extra)
        object.__setattr__(self, "extra", _ReadOnlyDict(copy.deepcopy(dict(self.extra))))


@dataclass(frozen=True)
class RepinContext:
    """What ``maxim device repin`` shows before it saves a new identity, and what ``maxim.devices.repin``'s
    ``confirm=`` callback receives: the same object, so the CLI and Python confirm the same facts (§3b, §4.2).

    ``name``: the entry. ``old``: the pin it has now (``DevicePin.UNPINNED`` for an unpinned entry). ``new``: the
    ``hardware_id`` the daemon reported over REST at ``address``. ``host``: the ``host:`` the write will set (the
    verified literal), or ``None`` when the address is left as it is. ``version``, ``robot_name`` and ``wlan_ip`` are
    the daemon's own (sanitised) report; ``last_seen`` is when ``old`` was last session-verified (``None``: never
    recorded).

    Forward-compat (CC3): path (a), defaults on every field plus a read-only ``extra`` escape hatch excluded from
    equality and hashing. Runtime-only, never persisted.
    """

    name: str = ""
    old: DevicePin = field(default_factory=lambda: DevicePin.UNPINNED)
    new: str = ""
    address: str = ""
    host: str | None = None
    version: str | None = None
    robot_name: str | None = None
    wlan_ip: str | None = None
    last_seen: str | None = None
    extra: Mapping[str, Any] = field(default_factory=dict, hash=False, compare=False)

    def __post_init__(self) -> None:
        _check_extra(self, self.extra)
        object.__setattr__(self, "extra", _ReadOnlyDict(copy.deepcopy(dict(self.extra))))

    def lines(self) -> tuple[str, ...]:
        """The context as the plain-text lines ``maxim device repin`` prints."""
        old = str(self.old) if self.old.is_pinned else "UNPINNED"
        return (
            f"entry        {self.name}",
            f"old pin      {old} (last seen: {self.last_seen or 'never recorded'})",
            f"new pin      {self.new}",
            f"reported at  {self.address} (wlan_ip {self.wlan_ip or 'not reported'})",
            f"daemon       {self.robot_name or 'unnamed'}, version {self.version or 'unknown'}",
            f"host:        {'set to ' + self.host if self.host else 'unchanged'}",
        )


@dataclass(frozen=True)
class LaunchPlan:
    """What ``maxim embody`` checked and will launch: ``maxim.devices.plan_launch``'s answer (#1806 PR 2b-ii, §3a).

    ``device`` is the resolved entry (``ResolvedDevice``: the verified IPv4 and pin, or what could not be probed).
    ``mode`` is the embodied run mode and ``mode_source`` where it came from (``"typed"``, ``"launch:"`` or
    ``"default"``); ``operational_mode`` the capability the run gets and ``operational_source`` (``"typed"``, the
    operator's grant, or ``"run mode"``, what the run mode implies). ``head_moves``: whether the run starts with the
    wake-up motion and the agent loop. ``llm`` is the typed or ``launch:`` profile (``None``: neither) with
    ``llm_source``, where the plan's model came from; ``llm_profile`` is the profile the run will load (``llm``, else
    the session's pin, ``MAXIM_LLM_PROFILE`` or ``maxim config``; ``None``: not pinned, the run chooses at start) and
    ``llm_cloud`` whether it is a cloud model (``None``: no profile, or not a registered one).
    ``media_backend`` is the entry's configured backend; ``media_required`` is ``True`` unless ``--no-media`` was
    given (owner D30): the run carries ``--require-media``, enforced wherever it perceives (§3a, D28). ``interactive`` is the typed or
    ``launch:`` value (``None``: the run's default). ``unpinned`` is the operator's typed grant. ``preflight`` is how
    far the daemon was checked before launch (``"verified"``, ``"reachable"``, ``"checked at connect (tunnel)"`` or
    ``"not probed"``), and ``warnings`` the advisories the plan block prints; neither is enforcement, which is the
    connect's (§3a "Preflight").

    The launch carries ``device``'s pin and address forward as typed values (owner D29): nothing is re-resolved.

    Forward-compat (CC3): path (a), defaults on every field plus a read-only ``extra`` escape hatch excluded from
    equality and hashing. Runtime-only, never persisted.
    """

    device: ResolvedDevice = field(default_factory=ResolvedDevice)
    mode: str = "exploration"
    mode_source: str = "default"
    operational_mode: str = "active"
    operational_source: str = "run mode"
    head_moves: bool = True
    llm: str | None = None
    llm_source: str = "not pinned"
    llm_profile: str | None = None
    llm_cloud: bool | None = None
    media_backend: str = "default"
    media_required: bool = False
    interactive: bool | None = None
    unpinned: bool = False
    preflight: str = "not probed"
    warnings: tuple[str, ...] = ()
    extra: Mapping[str, Any] = field(default_factory=dict, hash=False, compare=False)

    def __post_init__(self) -> None:
        _check_extra(self, self.extra)
        object.__setattr__(self, "extra", _ReadOnlyDict(copy.deepcopy(dict(self.extra))))
        object.__setattr__(self, "warnings", tuple(self.warnings))

    @property
    def name(self) -> str:
        return self.device.entry.name

    def _llm_line(self) -> str:
        if self.llm_profile is None:  # no reader of the run's unpinned choice without side effects yet (#1961)
            return "not pinned: chosen when the run starts (a saved --llm, a leader, a cloud API key or this host)"
        cloud = {True: ", cloud model", False: ", local model", None: ", not a registered profile"}[self.llm_cloud]
        return f"{self.llm_profile}{cloud} ({self.llm_source})"

    def lines(self) -> tuple[str, ...]:
        """The plan block ``maxim embody`` prints (§3a step 3)."""
        entry, dev = self.device.entry, self.device
        pin = str(entry.pin) if entry.pin.is_pinned else "UNPINNED (no identity check)"
        llm = self._llm_line()
        from maxim.modes.definitions import PERCEPTION_RUN_MODES

        required = (
            ", camera required live at connect"
            if self.mode in PERCEPTION_RUN_MODES
            else ", camera required once the run switches to live or exploration"
        )
        media = f"{self.media_backend}" + (required if self.media_required else ", camera not required (--no-media)")
        head = "yes (wake-up motion and the agent loop)" if self.head_moves else "no (until a wake word)"
        return (
            f"device       {entry.name} (selected by maxim embody)",
            f"address      {dev.address or 'not resolved'} ({self.preflight})",
            f"identity     {pin}",
            f"body         {entry.config.get('body') or 'none declared'}",
            f"run mode     {self.mode} ({self.mode_source})",
            f"operational  {self.operational_mode} ({self.operational_source})",
            f"head moves   {head}",
            f"llm          {llm}",
            f"media        {media}",
        )


# ─── device-reported text (§6, adversarial A12) ───


def sanitise_reported(value: object, *, limit: int) -> str | None:
    """A device-reported scalar made safe to store and log; ``None`` for a non-scalar or an empty result.

    The one sanitiser for text a device or an advertisement controls (daemon status fields, and in PR 3 mDNS TXT
    values), applied where the value enters, so every later log line and display holds the sanitised form: every
    non-printable character becomes ``?`` (C0/C1 controls such as ESC/OSC, Unicode format characters ``Cf`` such as
    bidi overrides, line and paragraph separators), and the text is cut to ``limit`` characters. A bool is not a
    scalar here. Rich markup is escaped where Rich renders (the 1d-ii CLI), not here: the stored value stays the
    plain text every other consumer (``print``, ``--json``, logs) shows (review 1d-i A5/W2).
    """
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        return None
    text = "".join(ch if ch.isprintable() else "?" for ch in str(value))[:limit]
    return text or None
