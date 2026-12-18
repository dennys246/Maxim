"""Robot configuration loader.

Loads robot configurations from YAML files and initializes
the RobotRegistry with configured robots.
"""

from __future__ import annotations

import logging
import math
import os
import re
from collections.abc import Callable, Hashable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar

import yaml

from maxim.exceptions import ConfigurationError, InvalidConfigError, RobotsConfigError
from maxim.hardware.devices_types import HARDWARE_ID_PATTERN, UNPINNED_LITERAL, DeviceEntry, DevicePin, ResolvedDevice
from maxim.hardware.registry import RobotRegistry
from maxim.utils.format_version import check_format_version

logger = logging.getLogger(__name__)

# robots.yaml lives in exactly one place: ``<data_home>/robots.yaml``
# (``~/.maxim`` unless ``MAXIM_DATA_HOME`` overrides — the same resolution
# as every other persisted surface). There is no ``./robots.yaml`` cwd
# fallback (#1806 owner decision D11): a file planted in the working
# directory must never pick the robot a run connects to.
ROBOTS_YAML_NAME = "robots.yaml"
ROBOTS_YAML_BAK = "robots.yaml.bak"  # the one-time copy of a hand-written file, before its first rewrite (§7, D5)
_WRITE_LOCK_TIMEOUT_S = 5.0
_T = TypeVar("_T")

DEFAULT_ROBOT_NAME = "reachy_mini"


def resolve_daemon_name(typed: str | None, *, typed_source: str = "--robot-name") -> tuple[str, str]:
    """The robot's daemon name for a run, and which source chose it: ``(name, source)`` (#1806 PR 0).

    The ONE copy of the legacy chain: the typed ``--robot``/``--robot-name``, else ``$MAXIM_ROBOT_NAME``, else
    ``reachy_mini``. ``selfy.Maxim`` and the CLI's startup log read the same chain; the name dialled can still differ
    from the one logged, because a matched entry's ``config.robot_name`` wins over it (``select_robot``, review A7).
    An empty string, typed or in the environment, counts as unset (the repo's env convention), so a blank value can
    never become a ``.local`` dial. Since PR 0 ``MAXIM_ROBOT_NAME`` is read here, at resolution time, not as the
    argparse default. ``typed_source`` labels a typed name: the CLI's flag by default, ``"argument"`` for a library
    caller's ``Maxim(robot_name=...)`` (#1806 PR 1c, PR 0 review A12), so the label never claims a flag nobody typed.
    """
    import os

    if typed:
        return typed, typed_source
    env_name = os.environ.get("MAXIM_ROBOT_NAME") or ""
    if env_name:
        return env_name, "$MAXIM_ROBOT_NAME"
    return DEFAULT_ROBOT_NAME, "default"


# The robots.yaml format this build reads and (from #1806 PR 2) writes. A file with a root ``_format_version`` is
# writer-managed: every entry must then carry ``hardware_id:`` (``unpinned`` when it has no pin).
ROBOTS_FORMAT_VERSION = "1.0"

# The entry-level keys, exactly (#1806 §4.1). Anything else, a typo such as ``hardware_idd:`` included, is a
# RobotsConfigError, so a typo can never yield a silently unpinned entry.
ROOT_KEYS = frozenset({"robots", "_format_version"})
ENTRY_KEYS = frozenset({"type", "primary", "config", "kind", "hardware_id", "hostname", "launch"})
_ENTRY_ONLY_KEYS = ("hardware_id", "hostname")  # refused under ``config:``, where nothing would read them
ENTRY_KINDS = frozenset({"robot"})  # reserved; one kind exists today (§1)
# ``launch:`` holds the run defaults ``maxim embody`` uses (#1806 PR 2b); never ``operational_mode`` (D8).
_LAUNCH_KEYS: dict[str, type] = {"mode": str, "llm": str, "interactive": bool}

# The Reachy Mini SDK's own vocabularies, matched on ``value.lower()`` exactly as the SDK normalises them
# (ReachyMini._normalize_connection_mode and _configure_mediamanager), so Maxim's classification and the SDK's
# can never disagree.
REACHY_CONNECTION_MODES = frozenset({"auto", "localhost_only", "network"})
# Every backend the SDK resolves to LOCAL: it reads the Maxim HOST's camera IPC socket and host audio, whatever the
# connection mode. On a networked robot that is always the wrong body.
REACHY_LOCAL_MEDIA = frozenset(
    {"local", "gstreamer", "gstreamer_no_video", "sounddevice_no_video", "sounddevice_opencv"}
)
REACHY_REMOTE_MEDIA = frozenset({"default", "auto", "webrtc", "no_media"})


_MERGE_TAG = "tag:yaml.org,2002:merge"


class _NoDuplicateKeysLoader(yaml.SafeLoader):
    """``yaml.SafeLoader`` that refuses a duplicate mapping key (#1806 PR 1a review E1).

    PyYAML keeps the LAST duplicate silently, so a second ``hardware_id: unpinned`` line under an entry, or a second
    entry with the same id, would replace the first without a word. The check runs in the COMPOSER, where PyYAML
    builds each mapping node exactly once (an inline merge value included) before any merge flattening or
    construction: two constructor-level attempts each broke a legitimate merge, because ``flatten_mapping`` rewrites
    nodes in place (delta rounds 3 and 4). Merge keys are skipped, so ``<<: *base`` followed by an explicit key stays
    a standard override; a second merge key in one mapping is refused, since its precedence would depend on the
    spelling. Construction is SafeLoader's own, unchanged.
    """

    def construct_object(self, node: yaml.Node, deep: bool = False) -> Any:
        """SafeLoader's construction, with its raw scalar errors typed (round 6 J1).

        SafeLoader's scalar constructors raise bare ``KeyError`` (``!!bool maybe``), ``AttributeError``
        (``!!timestamp abc``), ``IndexError`` (``!!int ''``) and ``ValueError`` (``!!int abc``); each becomes a
        ``ConstructorError`` at the node, so :meth:`RobotsConfig.from_yaml` reports it as a ``RobotsConfigError``.
        """
        try:
            return super().construct_object(node, deep=deep)
        except (KeyError, AttributeError, IndexError, ValueError, TypeError) as e:
            raise yaml.constructor.ConstructorError(
                None, None, f"cannot construct {node.tag} value {getattr(node, 'value', '')!r}: {e}", node.start_mark
            ) from e

    def compose_mapping_node(self, anchor: Any) -> yaml.MappingNode:
        node = super().compose_mapping_node(anchor)
        seen: set[Any] = set()
        merge_seen = False
        for key_node, _value_node in node.value:
            if key_node.tag == _MERGE_TAG:
                if merge_seen:
                    raise yaml.composer.ComposerError(
                        "while composing a mapping",
                        node.start_mark,
                        "found a second merge key '<<'",
                        key_node.start_mark,
                    )
                merge_seen = True
                continue
            if not isinstance(key_node, yaml.ScalarNode):
                continue  # a collection key: SafeLoader refuses it as unhashable at construction
            key = self.construct_object(key_node)
            if not isinstance(key, Hashable):
                # A collection-tagged scalar key (``!!set q:``). Checked explicitly, as SafeLoader does: ``set() in
                # seen`` does not raise (sets are looked up as frozensets), but ``seen.add`` would, untyped.
                raise yaml.composer.ComposerError(
                    "while composing a mapping",
                    node.start_mark,
                    f"found an unhashable key {key!r}",
                    key_node.start_mark,
                )
            if key in seen:
                raise yaml.composer.ComposerError(
                    "while composing a mapping", node.start_mark, f"found duplicate key {key!r}", key_node.start_mark
                )
            seen.add(key)
        return node


def _entry_error(robot_id: str, message: str) -> RobotsConfigError:
    return RobotsConfigError(f"robots.yaml entry {robot_id!r}: {message}")


def _parse_pin(robot_id: str, data: dict[str, Any], *, managed: bool) -> DevicePin:
    """The entry's ``hardware_id:`` as a :class:`DevicePin`. Absent means unpinned only in a hand-written file."""
    if "hardware_id" not in data:
        if managed:
            raise _entry_error(
                robot_id,
                "'hardware_id' is required in a writer-managed robots.yaml (one with _format_version); "
                f"write 'hardware_id: {UNPINNED_LITERAL}' for an entry with no pin",
            )
        return DevicePin.UNPINNED
    raw = data["hardware_id"]
    if not isinstance(raw, str):
        # An unquoted all-digit id loads as an int (as octal with a leading 0); never coerce it.
        raise _entry_error(
            robot_id, f"'hardware_id' must be a quoted string, got {type(raw).__name__} {raw!r} (quote it)"
        )
    if raw == UNPINNED_LITERAL:
        return DevicePin.UNPINNED
    if HARDWARE_ID_PATTERN.fullmatch(raw) is None:
        raise _entry_error(
            robot_id, f"'hardware_id' must be 16 lowercase hex characters or {UNPINNED_LITERAL!r}, got {raw!r}"
        )
    return DevicePin(raw)


def _parse_launch(robot_id: str, raw: Any) -> dict[str, Any]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise _entry_error(robot_id, f"'launch' must be a mapping, got {type(raw).__name__}")
    if "operational_mode" in raw:
        raise _entry_error(
            robot_id,
            "'launch' never holds operational_mode (#1806 D8): the operational mode is chosen at launch, not stored",
        )
    unknown = sorted(str(k) for k in raw if k not in _LAUNCH_KEYS)
    if unknown:
        raise _entry_error(robot_id, f"unknown 'launch' key(s) {unknown}; allowed: {sorted(_LAUNCH_KEYS)}")
    for key, value in raw.items():
        if type(value) is not _LAUNCH_KEYS[key]:
            raise _entry_error(robot_id, f"'launch.{key}' must be a {_LAUNCH_KEYS[key].__name__}, got {value!r}")
    from maxim.modes.definitions import EMBODIED_RUN_MODES

    if "mode" in raw and raw["mode"] not in EMBODIED_RUN_MODES:  # §3a: agentic and operational names are refused
        raise _entry_error(
            robot_id, f"'launch.mode' must be an embodied run mode {sorted(EMBODIED_RUN_MODES)}, got {raw['mode']!r}"
        )
    return dict(raw)


def check_reachy_media(
    config: dict[str, Any], *, where: str, error: type[ConfigurationError] = RobotsConfigError
) -> dict[str, Any]:
    """A copy of a Reachy connect config with ``connection_mode``/``media_backend`` canonical, or a typed refusal.

    Owner rule (#1806, 2026-11-25): a LOCAL media backend (``local`` or any alias the SDK resolves to LOCAL) reads
    the Maxim host's camera and audio, so it is allowed only when the lowercased ``connection_mode`` is exactly
    ``localhost_only`` and the entry is not ``tunnel: true``. Everything else counts as networked: an absent mode
    (``network``), ``auto`` (the SDK falls back to the network and opens the camera in the same call), and a
    tunnel. Unknown values and non-strings are refused rather than left to the SDK, which falls back to
    auto-detect on an unknown backend. ``tunnel`` must be a real bool: the controller branches on truthiness, so a
    quoted ``"true"`` would open the tunnel while a bool check called the entry "not a tunnel". ``where`` names
    the source in the error.

    The ONE copy of this rule: ``ReachyMiniController.__init__`` calls it too (approach note §4.2, "in the
    controller"), so a directly built controller is held to it, and nothing re-implements the sets. Since #1806
    PR 1b a ``tunnel: true`` entry dials its tunnel in ``network`` mode, so ``default``/``auto`` media can no longer
    resolve to LOCAL. Residual: a manual SSH tunnel written as ``localhost_only`` passes here; for a PINNED entry the
    controller's onboard proof refuses LOCAL on it, but an unpinned one cannot be proven (stated, plan §4.2 M10-3).
    """
    out = dict(config)
    tunnel = out.get("tunnel", False)
    if type(tunnel) is not bool:
        raise error(f"{where}: 'tunnel' must be true or false (unquoted), got {tunnel!r}")
    mode = out.get("connection_mode")
    if "connection_mode" in out:  # a present null is refused too: the SDK would call None.lower()
        if not isinstance(mode, str) or mode.lower() not in REACHY_CONNECTION_MODES:
            raise error(f"{where}: 'connection_mode' must be one of {sorted(REACHY_CONNECTION_MODES)}, got {mode!r}")
        out["connection_mode"] = mode.lower()
    media = out.get("media_backend")
    if "media_backend" in out:
        known = REACHY_LOCAL_MEDIA | REACHY_REMOTE_MEDIA
        if not isinstance(media, str) or media.lower() not in known:
            # YAML ``no`` parses as a bool, so ``media_backend: no`` lands here rather than meaning no_media.
            raise error(f"{where}: 'media_backend' must be one of {sorted(known)}, got {media!r}")
        out["media_backend"] = media.lower()
        if out["media_backend"] in REACHY_LOCAL_MEDIA and (out.get("connection_mode") != "localhost_only" or tunnel):
            raise error(
                f"{where}: media_backend {media!r} reads THIS machine's camera and audio, so it is allowed only "
                "for connection_mode: localhost_only without tunnel: true (Maxim running on the robot itself). "
                "For a networked robot use media_backend: default (WebRTC from the robot) or no_media"
            )
    return out


@dataclass
class RobotConfig:
    """Configuration for a single robot.

    ``hardware_id`` is the entry's identity pin (never ``None``; :attr:`DevicePin.UNPINNED` when it has none),
    ``hostname`` the name to re-resolve when ``config.host`` is absent, and ``launch`` the stored run defaults
    (#1806 §4.1). ``kind`` is reserved and is ``"robot"`` today.
    """

    robot_id: str
    robot_type: str
    primary: bool = False
    config: dict[str, Any] = field(default_factory=dict)
    hardware_id: DevicePin = field(default_factory=lambda: DevicePin.UNPINNED)
    hostname: str | None = None
    launch: dict[str, Any] = field(default_factory=dict)
    kind: str = "robot"

    def __post_init__(self) -> None:
        """The typed-field invariants, on EVERY construction (#1806 PR 1a review W1).

        In the constructor rather than :meth:`from_dict`, so a ``RobotConfig`` built directly (the public
        ``maxim.hardware`` export, the bulk connect) cannot bypass them: a str ``hardware_id`` or a LOCAL media
        backend on a networked Reachy is refused here too. ``config`` is replaced by its canonical copy. The checks
        hold at construction only: the class stays mutable, and no ``src/`` caller mutates an entry after it.
        """
        if not isinstance(self.robot_id, str) or not self.robot_id:
            raise RobotsConfigError(f"robots.yaml: a robot id must be a non-empty name, got {self.robot_id!r}")
        rid = self.robot_id
        if not isinstance(self.robot_type, str) or not self.robot_type:
            raise _entry_error(rid, f"'type' must be a non-empty string, got {self.robot_type!r}")
        if type(self.primary) is not bool:
            # ``primary: 1`` or a quoted "false" (truthy) would otherwise pick the robot.
            raise _entry_error(rid, f"'primary' must be true or false (unquoted), got {self.primary!r}")
        if not isinstance(self.kind, str) or self.kind not in ENTRY_KINDS:
            raise _entry_error(rid, f"'kind' must be one of {sorted(ENTRY_KINDS)}, got {self.kind!r}")
        if not isinstance(self.hardware_id, DevicePin):
            raise _entry_error(rid, f"'hardware_id' must be a DevicePin, got {type(self.hardware_id).__name__}")
        hostname = self.hostname
        if hostname is not None and (not isinstance(hostname, str) or not hostname or hostname != hostname.strip()):
            raise _entry_error(rid, f"'hostname' must be a non-empty name, got {hostname!r}")
        if not isinstance(self.config, dict):
            raise _entry_error(rid, f"'config' must be a mapping, got {type(self.config).__name__}")
        if self.robot_type == "reachy_mini":
            self.config = check_reachy_media(self.config, where=f"robots.yaml entry {rid!r}")

    @classmethod
    def from_dict(cls, robot_id: str, data: dict[str, Any], *, managed: bool = False) -> RobotConfig:
        """Create from configuration dict.

        ``type`` defaults to ``"reachy_mini"`` for legacy reasons (Reachy Mini
        was the first supported robot). For other robots, set ``type`` explicitly
        in the YAML — e.g. ``type: atlas`` or ``type: spot``. The
        :class:`~maxim.hardware.registry.RobotRegistry` auto-discovers
        controllers via the ``maxim.robots`` entry-point group, so any installed
        plugin can be referenced by its registered name.

        Strict (#1806 PR 1a): the entry keys are exactly :data:`ENTRY_KEYS`, ``primary`` is a real bool,
        ``hardware_id`` is a quoted 16-hex id or ``unpinned`` (required when ``managed``, i.e. the file has a
        ``_format_version``), and a ``reachy_mini`` entry's ``config`` passes :func:`check_reachy_media`. Every
        violation is a :class:`~maxim.exceptions.RobotsConfigError`; nothing is coerced.
        """
        unknown = sorted(str(k) for k in data if k not in ENTRY_KEYS)
        if unknown:
            raise _entry_error(robot_id, f"unknown key(s) {unknown}; allowed: {sorted(ENTRY_KEYS)}")
        if "config" in data and not isinstance(data["config"], dict):
            # ``config: null`` (an empty ``config:`` line) or a scalar would
            # otherwise TypeError in dict() or silently drop every key.
            raise _entry_error(
                robot_id,
                f"'config' must be a mapping, got {type(data['config']).__name__} "
                "(an empty 'config:' line is null; remove it or give it keys)",
            )
        config = dict(data.get("config", {}))
        misplaced = [k for k in _ENTRY_ONLY_KEYS if k in config]
        if misplaced:
            raise _entry_error(robot_id, f"{misplaced} belong at the entry level, not under 'config:'")
        return cls(
            robot_id=robot_id,
            robot_type=data.get("type", "reachy_mini"),
            primary=data.get("primary", False),
            config=config,
            hardware_id=_parse_pin(robot_id, data, managed=managed),
            hostname=data.get("hostname"),
            launch=_parse_launch(robot_id, data.get("launch")),
            kind=data.get("kind", "robot"),
        )


def _is_writer_managed(data: dict[str, Any]) -> bool:
    """Whether the file is writer-managed (has a ``_format_version``); refuses a malformed or newer one.

    Absent means a hand-written legacy file, accepted without :func:`check_format_version`'s "re-save" warning,
    which it always emits for an absent key. A present value must be a quoted string (an unquoted ``2.0`` is a
    float, and must not read as legacy). A newer version is refused, modelled on
    ``config_writer._refuse_if_newer``: this build cannot know what the newer keys mean.
    """
    if "_format_version" not in data:
        return False
    raw = data["_format_version"]
    if not isinstance(raw, str) or not raw:
        raise RobotsConfigError(f"robots.yaml: _format_version must be a quoted string, got {raw!r} (quote it)")
    if re.fullmatch(r"[0-9]+\.[0-9]+", raw) is None:
        raise RobotsConfigError(f"robots.yaml: _format_version {raw!r} is not a major.minor version such as '1.0'")
    major, minor = (int(p) for p in raw.split("."))
    known = tuple(int(p) for p in ROBOTS_FORMAT_VERSION.split("."))
    if (major, minor) > known:
        raise RobotsConfigError(
            f"robots.yaml was written by a newer Maxim (_format_version {raw!r}; this build reads "
            f"{ROBOTS_FORMAT_VERSION}). Upgrade Maxim: this build cannot know what the newer keys mean"
        )
    if major < known[0]:
        raise RobotsConfigError(f"robots.yaml: _format_version {raw!r} is not a version any Maxim wrote")
    check_format_version(data, "robots_yaml", log=logger)
    return True


@dataclass
class RobotsConfig:
    """Configuration for all robots."""

    robots: list[RobotConfig] = field(default_factory=list)

    def __post_init__(self) -> None:
        """At most one primary and unique ids, on every construction (#1806 PR 1a review W1)."""
        ids = [r.robot_id for r in self.robots]
        duplicates = sorted({i for i in ids if ids.count(i) > 1})
        if duplicates:
            raise RobotsConfigError(f"robots.yaml has more than one entry with the id {duplicates}")
        primaries = [r.robot_id for r in self.robots if r.primary]
        if len(primaries) > 1:
            # Pre-fix the first one silently won, so reordering the file switched robots.
            raise RobotsConfigError(f"robots.yaml marks more than one entry primary: {primaries}; keep one")

    @classmethod
    def from_dict(cls, data: Any) -> RobotsConfig:
        """Create from a parsed robots.yaml mapping.

        Raises :class:`~maxim.exceptions.RobotsConfigError` when the top
        level, ``robots:``, or any entry is not a mapping, or an entry's
        ``config:`` is not one (#1806 PR 0). Pre-fix a non-dict entry was
        skipped silently, so a typo'd entry quietly vanished from the
        registry and the run connected to whatever was left.
        """
        if not isinstance(data, dict):
            raise RobotsConfigError(f"robots.yaml must be a mapping with a 'robots:' key, got {type(data).__name__}")
        unknown_root = sorted(str(k) for k in data if k not in ROOT_KEYS)
        if unknown_root:
            # A ``robotz:`` typo would otherwise mean no robots, and the run would connect with defaults.
            raise RobotsConfigError(
                f"robots.yaml: unknown top-level key(s) {unknown_root}; allowed: {sorted(ROOT_KEYS)}"
            )
        managed = _is_writer_managed(data)
        robots_data = data.get("robots")
        if robots_data is None:  # absent, or an empty ``robots:`` line: no entries
            robots_data = {}
        if not isinstance(robots_data, dict):
            raise RobotsConfigError(
                f"robots.yaml 'robots:' must be a mapping of robot id to entry, got {type(robots_data).__name__}"
            )
        robots = []
        for robot_id, robot_config in robots_data.items():
            if not isinstance(robot_id, str) or not robot_id:
                # YAML would make ``yes:`` the id 'True' and ``1:`` collide with ``'1':``; never coerce an id.
                raise RobotsConfigError(f"robots.yaml: a robot id must be a non-empty quoted name, got {robot_id!r}")
            if not isinstance(robot_config, dict):
                raise RobotsConfigError(
                    f"robots.yaml entry {robot_id!r} must be a mapping, got {type(robot_config).__name__}"
                )
            robots.append(RobotConfig.from_dict(robot_id, robot_config, managed=managed))
        return cls(robots=robots)

    @classmethod
    def from_yaml(cls, path: str | Path) -> RobotsConfig:
        """Load configuration from a YAML file.

        A missing file is not an error: it means no entries. Anything else
        that stops the file being read as a registry (unreadable, a YAML
        parse error, a malformed shape) raises
        :class:`~maxim.exceptions.RobotsConfigError` naming the path. Pre-fix
        every such error was logged and an EMPTY config returned, so a robot
        run with a broken file connected with defaults (silent-wrong).
        """
        path = Path(path).expanduser()

        if not path.exists():
            logger.debug("Robot config not found: %s", path)
            return cls()

        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, ValueError) as e:  # ValueError: a file that is not UTF-8 (UnicodeDecodeError)
            raise RobotsConfigError(f"cannot read robot config {path}: {e}") from e
        data = _load_raw(text, path)  # the writer's parse too (review 2-i A5); an empty file is {}
        try:
            return cls.from_dict(data)
        except RobotsConfigError as e:
            raise RobotsConfigError(f"{path}: {e}") from e

    def get_primary(self) -> RobotConfig | None:
        """Get the primary robot configuration."""
        for robot in self.robots:
            if robot.primary:
                return robot
        return self.robots[0] if self.robots else None

    def get(self, robot_id: str | None) -> RobotConfig | None:
        """Get a robot config by id, or ``None`` if not found / id is falsy."""
        if not robot_id:
            return None
        for robot in self.robots:
            if robot.robot_id == robot_id:
                return robot
        return None


def resolve_body_ref(robot_config: RobotConfig | None) -> str | None:
    """Resolve the SEM body component ref for a robot from its config.

    The body is declared in ``robots.yaml`` via the free-form ``config`` dict
    — ``config: {body: bodies/reachy_mini}`` — NOT a typed ``RobotConfig`` field (per
    the CC10 / review NH-2 rule: ride the existing free-form dict rather than a
    schema change). This is the ``[declaration]`` seam the embodiment-runtime
    wiring (Track 1) and the audio reflex (Track 2) both build on.

    Returns the declared component ref, or ``None`` when no body is declared.
    ``None`` means "wire no embodiment" — the safe default: the runtime keeps
    its current bodiless behavior and the per-iteration drift tick is a no-op.
    Body-wiring is therefore **opt-in**; defaulting it on per robot_type is a
    separate, deliberate decision (bundled with body_state wiring + the Acting
    Coach drive-modulation fix), not a silent behavior change here.
    """
    if robot_config is None:
        return None
    declared = robot_config.config.get("body")
    return str(declared) if declared else None


def robots_yaml_data_home() -> Path:
    """The data home robots.yaml resolves under, refusing what would mislead it.

    Raises :class:`~maxim.exceptions.RobotsConfigError` for a RELATIVE
    ``MAXIM_DATA_HOME`` (it would resolve against whatever cwd the run
    started in, so a harness child could read a planted or the operator's
    real file) and when the data home cannot be resolved at all. Scoped to
    robots.yaml resolution only: ``utils/paths.py::data_home()`` itself
    keeps accepting relative dirs, which benchmarks rely on.
    """
    import os

    from maxim.utils.paths import data_home

    raw = os.environ.get("MAXIM_DATA_HOME", "")
    if raw and not Path(raw).is_absolute():
        raise RobotsConfigError(
            f"MAXIM_DATA_HOME={raw!r} is relative; robots.yaml resolution needs an absolute path "
            "(a relative one resolves against the run's cwd)"
        )
    try:
        home = data_home()
    except (OSError, RuntimeError, KeyError) as e:
        # Do NOT fall back to a hardcoded "~/.maxim/robots.yaml" or to
        # "no file": inside an isolated harness run either would silently
        # pick the robot (the operator's real file, or defaults).
        raise RobotsConfigError(f"cannot resolve the data home for robots.yaml: {e}") from e
    if not home.is_absolute():
        raise RobotsConfigError(f"data home {str(home)!r} is relative; robots.yaml resolution needs an absolute path")
    return home


def find_config_file(search_paths: list[str] | None = None) -> Path | None:
    """Find the robots.yaml to load, or ``None`` when there is none.

    Default: ``<data_home>/robots.yaml`` only (``~/.maxim`` unless
    ``MAXIM_DATA_HOME`` overrides). The ``./robots.yaml`` cwd fallback is
    gone (#1806 D11). Raises :class:`~maxim.exceptions.RobotsConfigError`
    when the data home is relative or cannot be resolved. An explicit
    ``search_paths`` is searched in order instead.
    """
    if search_paths is not None:
        paths = [Path(p).expanduser() for p in search_paths]
    else:
        paths = [robots_yaml_data_home() / ROBOTS_YAML_NAME]

    for path in paths:
        if path.exists():
            return path

    return None


def write_robots_config(edit: Callable[[dict[str, Any]], _T]) -> _T:
    """THE robots.yaml writer (#1806 PR 2-i, approach note §7): apply ``edit`` to the raw mapping under a lock.

    Always ``<data_home>/robots.yaml``. Under a ``FileLock`` beside it: the file is read as a raw mapping (not through
    the lossy dataclasses, so every key the dataclasses do not model survives) and must load as a valid registry,
    which also refuses a file written by a newer Maxim; ``edit`` mutates that mapping and returns a value for the
    caller; the result must load as a valid registry too, so the writer never leaves a file that no run can read.
    The output carries root ``_format_version: "1.0"`` and an explicit ``hardware_id:`` on every entry (``unpinned``
    when it has none: a writer-managed file requires the key, §4.1). Before the FIRST rewrite of a hand-written file
    (no ``_format_version``), its bytes are copied once to ``robots.yaml.bak`` (D5); comments do not survive a
    rewrite, and the backup is where they are kept. Written through ``atomic_write_text``, keeping the file's mode.

    The only callers are ``maxim/devices/_write.py`` (the operator verbs, D10) and the writer's own tests, enforced
    by an AST rule over every module (``utils/audit.py::robots_writer_violations``). Raises
    :class:`~maxim.exceptions.RobotsConfigError` (a broken or newer file, an edit that would break it, a relative data
    home, a lock held past its timeout) and whatever ``edit`` raises; nothing is written then.
    """
    from filelock import FileLock, Timeout

    from maxim.utils.atomic_io import atomic_write_text

    target = robots_yaml_data_home() / ROBOTS_YAML_NAME
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(str(target) + ".lock", timeout=_WRITE_LOCK_TIMEOUT_S):
            original = _read_text(target)
            data = _load_raw(original, target)
            RobotsConfig.from_dict(data)  # a broken or newer file is refused before any edit
            managed = "_format_version" in data
            edited = _unshare(data)  # YAML aliases become independent copies, so an edit never reaches two entries
            result = edit(edited)
            _normalise_for_write(edited)
            try:
                RobotsConfig.from_dict(edited)
            except RobotsConfigError as e:
                raise RobotsConfigError(f"refusing to write robots.yaml: the edit would leave it invalid ({e})") from e
            if original is not None and not managed:
                _back_up_once(original)
            atomic_write_text(str(target), _dump(edited), preserve_mode=True)
    except Timeout as e:
        raise RobotsConfigError(f"robots.yaml is locked by another writer ({target}.lock); try again") from e
    except OSError as e:
        raise RobotsConfigError(f"cannot write {target}: {e}") from e
    logger.info("robots.yaml written: %s", target)
    return result


def _read_text(target: Path) -> str | None:
    """robots.yaml's text, ``None`` when there is no file; unreadable or not UTF-8 is a ``RobotsConfigError``."""
    if not target.exists():
        return None
    try:
        return target.read_text(encoding="utf-8")
    except (OSError, ValueError) as e:  # ValueError: not UTF-8 (UnicodeDecodeError)
        raise RobotsConfigError(f"cannot read robot config {target}: {e}") from e


def _load_raw(text: str | None, target: Path) -> Any:
    """THE parse of robots.yaml text (the loader's and the writer's): ``{}`` for a missing or empty file, else the
    parsed value, shape unchecked (``RobotsConfig.from_dict`` judges it). A parse error or a duplicate key is a
    ``RobotsConfigError``; scalar errors are typed by the loader."""
    if text is None:
        return {}
    try:
        data = yaml.load(text, Loader=_NoDuplicateKeysLoader)  # noqa: S506 - a SafeLoader subclass
    except (yaml.YAMLError, ValueError) as e:
        raise RobotsConfigError(f"cannot read robot config {target}: {e}") from e
    return {} if data is None else data


def _normalise_for_write(data: dict[str, Any]) -> None:
    """Root ``_format_version`` and an explicit ``hardware_id:`` on every entry, in place (§4.1, §7)."""
    robots = data.get("robots")
    if robots is None:
        robots = data["robots"] = {}
    if isinstance(robots, dict):
        for entry in robots.values():
            if isinstance(entry, dict) and "hardware_id" not in entry:
                entry["hardware_id"] = UNPINNED_LITERAL
    rest = {k: v for k, v in data.items() if k != "_format_version"}
    data.clear()
    data["_format_version"] = ROBOTS_FORMAT_VERSION  # first, where a reader looks for it
    data.update(rest)


def _back_up_once(original: str) -> None:
    """Copy a hand-written file's bytes to ``robots.yaml.bak`` once; an existing backup is never overwritten."""
    from maxim.utils.atomic_io import atomic_write_text

    backup = robots_yaml_data_home() / ROBOTS_YAML_BAK  # beside target; spelled so the D20 guard sees it
    if backup.exists():
        logger.warning(
            "robots.yaml was hand-written again, but %s already holds an earlier copy and is never overwritten: this "
            "version's comments are not kept; copy the file aside first if you need them",
            backup,
        )
        return
    atomic_write_text(str(backup), original, initial_mode=0o600)
    logger.warning("robots.yaml was hand-written: kept a copy, comments included, at %s", backup)


def _unshare(value: Any, _open: frozenset[int] = frozenset()) -> Any:
    """A copy with every mapping and list rebuilt, so no two places share one object (a YAML alias, ``*x``).

    A container that contains itself (a recursive alias, ``&c {me: [*c]}``) cannot be written as a registry and is a
    ``RobotsConfigError``, not a ``RecursionError``.
    """
    if not isinstance(value, (dict, list)):
        return value
    if id(value) in _open:
        raise RobotsConfigError("robots.yaml contains a recursive YAML alias (a mapping or list inside itself)")
    inner = _open | {id(value)}
    if isinstance(value, dict):
        return {k: _unshare(v, inner) for k, v in value.items()}
    return [_unshare(v, inner) for v in value]


class _RobotsDumper(yaml.SafeDumper):
    """No anchors or aliases in the output, and a hardware-id-shaped string always quoted (``1e10000000000000`` is a
    float to a YAML 1.2 reader)."""

    def ignore_aliases(self, data: Any) -> bool:
        return True


def _represent_str(dumper: yaml.SafeDumper, value: str) -> yaml.Node:
    style = "'" if HARDWARE_ID_PATTERN.fullmatch(value) else None
    return dumper.represent_scalar("tag:yaml.org,2002:str", value, style=style)


_RobotsDumper.add_representer(str, _represent_str)


def _dump(data: dict[str, Any]) -> str:
    header = "# Maxim robot registry, written by `maxim device ...` / `maxim connect` (#1806).\n"
    header += "# Hand edits are kept, but comments are not"
    backup_exists = (robots_yaml_data_home() / ROBOTS_YAML_BAK).exists()
    header += ": robots.yaml.bak holds the first hand-written version.\n" if backup_exists else ".\n"
    body = yaml.dump(data, Dumper=_RobotsDumper, sort_keys=False, default_flow_style=False, allow_unicode=True)
    return header + body


def resolve_robot_entry(
    robots_config: RobotsConfig,
    robot_id: str | None,
) -> RobotConfig | None:
    """Resolve the declared robot entry for a runtime id — THE match rule.

    Exact ``robot_id`` match first; else fall back to the primary ONLY
    when it is unambiguous (a single robot, or one explicitly marked
    ``primary``) — never guess the first of several unmarked robots.
    It is the LEGACY match (#1806 PR 1c): :func:`select_robot` uses it for
    a typed ``--robot``/``--robot-name``, ``$MAXIM_ROBOT_NAME`` or no name,
    and :func:`resolve_connection_config` for a lookup by id. An explicit
    ``--device`` / ``$MAXIM_DEVICE`` name never falls back to the primary.
    """
    match = robots_config.get(robot_id)
    if match is None:
        has_explicit_primary = any(r.primary for r in robots_config.robots)
        if len(robots_config.robots) == 1 or has_explicit_primary:
            match = robots_config.get_primary()
    return match


# The environment variable that names a robots.yaml entry exactly, as ``--device`` does (#1806 PR 1c, §3.1).
DEVICE_ENV = "MAXIM_DEVICE"


@dataclass(frozen=True)
class RobotRequest:
    """What a robot run asked for, before robots.yaml is read (#1806 PR 1c, approach note §3.1).

    Built by :func:`robot_request` (precedence and the conflict refusal) and resolved by :func:`select_robot` on the
    run's ONE read of robots.yaml, so what the operator asked for and the entry it connects can never come from two
    reads. ``device`` is an explicit entry name (``--device`` or ``$MAXIM_DEVICE``, named by ``device_source``): a
    new, strict surface. Otherwise the run is legacy: ``typed_name`` is a typed ``--robot``/``--robot-name`` (or a
    library caller's ``robot_name=``, labelled by ``typed_source``), else ``$MAXIM_ROBOT_NAME``, else the default.
    ``unpinned`` is the operator's typed ``--unpinned`` grant. ``robot_id`` is a library caller's registry id
    override (``Maxim(robot_id=...)``), the legacy lookup key in place of the daemon name. ``media_required`` is the
    typed ``--require-media`` grant (#1806 PR 2b-i): the runtime requires a live camera at connect when its run mode
    perceives (``embodied_runtime.connection.ConnectionMixin._camera_required``). ``verified`` is ``maxim embody``'s
    checked plan (#1806 PR 2b-ii, owner D29): the selection refuses unless the entry is still exactly the one planned,
    and the connect dials the plan's verified address first, so nothing is re-resolved between the plan block and the
    launch.

    In-process only (the CLI hands it to ``selfy.Maxim``); it never persists or crosses a wire, so CC3 does not
    apply.
    """

    device: str | None = None
    device_source: str = "--device"
    typed_name: str | None = None
    typed_source: str = "--robot-name"
    unpinned: bool = False
    robot_id: str | None = None
    media_required: bool = False  # the run's typed --require-media (#1806 PR 2b-i): connect with the camera or refuse
    verified: ResolvedDevice | None = None  # maxim embody's resolution (PR 2b-ii, D29); only with ``device``

    def __post_init__(self) -> None:
        # a plan's address may only be dialled for the entry it planned: never for a legacy or another selection
        if self.verified is not None and (self.device is None or self.verified.entry.name != self.device):
            raise ValueError(
                f"RobotRequest.verified is for entry {self.verified.entry.name!r} and needs device= that names it "
                f"(got device={self.device!r})"
            )

    def describe(self) -> str:
        """The request for the startup log: never ``None``, and it names the source (§3.1, adversarial N12)."""
        grant = (", --unpinned" if self.unpinned else "") + (", --require-media" if self.media_required else "")
        if self.device is not None:
            return f"entry {self.device!r} ({self.device_source}{grant})"
        name, source = resolve_daemon_name(self.typed_name, typed_source=self.typed_source)
        return f"{name} ({source}{grant})"


@dataclass(frozen=True)
class RobotSelection:
    """The robot a run resolved to (#1806 PR 1c): the matched entry (or ``None``), the registry id, the daemon name
    the SDK is given, and the source that chose it. ``strict`` is D13′: the selection came from a new surface
    (``--device``/``$MAXIM_DEVICE``) or from a registry that pins any robot, so a failed connect ends the run (exit 2)
    instead of falling back to headless mode; only a legacy launch in a registry with no pin keeps that fallback.
    In-process only; CC3 does not apply."""

    entry: RobotConfig | None
    robot_id: str
    daemon_name: str
    source: str
    strict: bool = False


def robot_request(
    *,
    device: str | None = None,
    typed_name: str | None = None,
    unpinned: bool = False,
    typed_source: str = "--robot-name",
    robot_id: str | None = None,
    media_required: bool = False,
    log: logging.Logger | None = None,
) -> RobotRequest:
    """The run's :class:`RobotRequest` from typed flags and the environment, in §3.1's precedence.

    ``--device``, then a typed ``--robot``/``--robot-name``, then ``$MAXIM_DEVICE``; ``$MAXIM_ROBOT_NAME`` and the
    default are read later, by the legacy chain. Typed flags always beat environment variables, and an outranked
    ``$MAXIM_DEVICE`` is logged as ignored. ``--device`` together with ANY typed ``--robot``/``--robot-name`` is
    refused whatever the values; that is the whole definition of a conflict. A typed empty ``--device`` names no
    entry and is refused; an empty ``$MAXIM_DEVICE`` counts as unset, the repo's env convention (as
    ``$MAXIM_ROBOT_NAME`` in :func:`resolve_daemon_name`).
    """
    from maxim.exceptions import DeviceSelectionConflict

    log = log or logger
    if device is not None and typed_name is not None:
        raise DeviceSelectionConflict(
            f"--device {device!r} and --robot/--robot-name {typed_name!r} were both given; a run selects its robot "
            "one way."
        )
    env_device = os.environ.get(DEVICE_ENV) or None
    if device is not None or typed_name is not None:
        if env_device is not None:
            chosen = f"--device {device!r}" if device is not None else f"{typed_source} {typed_name!r}"
            log.info(
                "$%s=%r ignored: %s chose the robot (typed flags beat the environment)", DEVICE_ENV, env_device, chosen
            )
        if device is not None:
            _log_outranked_robot_name(f"--device {device!r}", log)
            return RobotRequest(
                device=_explicit_name(device, "--device"),
                unpinned=unpinned,
                robot_id=robot_id,
                media_required=media_required,
            )
        return RobotRequest(
            typed_name=typed_name,
            typed_source=typed_source,
            unpinned=unpinned,
            robot_id=robot_id,
            media_required=media_required,
        )
    if env_device is not None:
        _log_outranked_robot_name(f"${DEVICE_ENV}={env_device!r}", log)
        return RobotRequest(
            device=env_device,
            device_source=f"${DEVICE_ENV}",
            unpinned=unpinned,
            robot_id=robot_id,
            media_required=media_required,
        )
    return RobotRequest(unpinned=unpinned, robot_id=robot_id, media_required=media_required)


def _log_outranked_robot_name(chosen: str, log: logging.Logger) -> None:
    """Say that ``$MAXIM_ROBOT_NAME`` is ignored when an explicit device name outranks it (§3.1; review A8)."""
    env_name = os.environ.get("MAXIM_ROBOT_NAME") or ""
    if env_name:
        log.info("$MAXIM_ROBOT_NAME=%r ignored: %s chose the robot", env_name, chosen)


def _explicit_name(name: str, source: str) -> str:
    """An explicit entry name as given, or a :class:`~maxim.exceptions.DeviceNotFound` when it is empty."""
    from maxim.exceptions import DeviceNotFound

    if not name:
        raise DeviceNotFound(f"{source} is empty, so it names no robots.yaml entry; give an entry name or unset it")
    return name


def _addressless(entry: RobotConfig) -> bool:
    """An unpinned Reachy entry with nothing to dial but a guess: :func:`~maxim.hardware.reachy.probe.dial_target`, the
    one address rule the controller and doctor use, finds no address from its own fields (review A2: one copy)."""
    from maxim.hardware.reachy.probe import dial_target

    if entry.robot_type != "reachy_mini":
        return False
    mode = str(entry.config.get("connection_mode", "")).lower()
    if mode == "localhost_only" and not entry.config.get("tunnel"):
        return False  # onboard: it dials 127.0.0.1 and never guesses a <name>.local (review E1)
    found = dial_target(
        host=entry.config.get("host"),
        hostname=entry.hostname,
        daemon_name=entry.config.get("robot_name"),
        pinned=False,
    )
    return found is None


def entry_connect_config(entry: RobotConfig | None, defaults: dict[str, Any] | None = None) -> dict[str, Any]:
    """THE merge of a robots.yaml entry into a controller's connect config (#1806 PR 1c; review A3/W3/W4).

    The entry's ``config:`` wins over ``defaults`` (operator intent beats runtime convenience), and the entry-level
    ``hostname:`` (§4.2, never under ``config:``) is carried as ``hostname``. Every connect path uses it: the live run
    (:func:`resolve_robot_connection`), :func:`resolve_connection_config` and the Dormant bulk
    :func:`connect_configured_robots`, so a ``hostname:``-only entry connects the same way on each. Just the
    defaults when ``entry`` is ``None``.
    """
    merged = dict(defaults or {})
    if entry is not None:
        merged.update(entry.config)
        if entry.hostname:
            merged["hostname"] = entry.hostname
    return merged


def select_robot(robots_config: RobotsConfig, request: RobotRequest) -> RobotSelection:
    """THE selection rule (#1806 PR 1c, approach note §3.1): which entry a run connects, or a typed refusal.

    - **Explicit** (``--device`` / ``$MAXIM_DEVICE``): the entry with exactly that id, or refused. An unpinned entry
      needs ``--unpinned`` in ANY registry, and an unpinned Reachy entry with no address is refused even with it:
      the legacy chain (``$MAXIM_ROBOT_NAME``, ``reachy_mini.local``) could reach a different robot while the log
      named this entry. The daemon name is the entry's ``config.robot_name``, else ``reachy_mini``; for a pinned
      entry it never chooses the address (§4.2).
    - **Legacy** (typed ``--robot``/``--robot-name``, ``$MAXIM_ROBOT_NAME``, no name): today's
      :func:`resolve_robot_entry`, unchanged, with one addition, the pinned-registry rule: in a registry that pins
      any robot, a resolution that does not land on a pinned entry (no entry, an unpinned one, a name matching
      nothing) is refused unless ``--unpinned`` was typed. A registry with no pin keeps every legacy flow.

    Raises :class:`~maxim.exceptions.DeviceSelectionRefused`; nothing has been dialled.
    """
    if request.device is not None:
        return _select_explicit(robots_config, request)
    return _select_legacy(robots_config, request)


def mesh_node_names(*, why: str) -> list[str]:
    """The mesh node names (``~/.config/maxim/mesh.yml``); none on a solo box. One name namespace (#1806 §1): a
    device name may not also be a node's. A malformed or unreadable mesh.yml is a WARNING (``why`` says what is not
    being checked) and names nothing, so a broken mesh file never blocks a robot. The one reader of mesh.yml for
    device names: :func:`mesh_name_claim` and ``maxim discover``'s mesh-node listing."""
    from maxim.exceptions import ConfigDirUnreadable
    from maxim.peer.mesh_config import MeshConfigError, read_mesh_config

    try:
        mesh = read_mesh_config()
    except (MeshConfigError, ConfigDirUnreadable, OSError) as e:
        logger.warning("mesh.yml could not be read (%s); %s", e, why)
        return []
    return [node.name for node in mesh.nodes] if mesh is not None else []


def mesh_name_claim(name: str) -> str | None:
    """The mesh node name that claims ``name``, compared casefolded, else ``None`` (:func:`mesh_node_names`)."""
    folded = name.casefold()
    names = mesh_node_names(why=f"not checking {name!r} against mesh node names")
    return next((node for node in names if node.casefold() == folded), None)


def _select_explicit(robots_config: RobotsConfig, request: RobotRequest) -> RobotSelection:
    from maxim.exceptions import DeviceAddressless, DeviceNameClaimed, DeviceNotFound, DeviceUnpinned

    name, source = str(request.device), request.device_source
    entry = robots_config.get(name)
    claimed = mesh_name_claim(name) if entry is not None else None
    if claimed is not None:
        raise DeviceNameClaimed(
            f"{source} {name!r} is also the mesh node {claimed!r}; one name cannot mean a robot and a machine"
        )
    if entry is None:
        known = ", ".join(sorted(r.robot_id for r in robots_config.robots)) or "none"
        raise DeviceNotFound(
            f"{source} {name!r} names no robots.yaml entry (entries: {known}); an explicit device name must match "
            "an entry exactly"
        )
    if not entry.hardware_id.is_pinned and not request.unpinned:
        raise DeviceUnpinned(
            f"robots.yaml entry {name!r} is not pinned (no hardware_id:), and {source} connects only to a pinned "
            "entry without --unpinned"
        )
    if not entry.hardware_id.is_pinned and _addressless(entry):
        raise DeviceAddressless(
            f"robots.yaml entry {name!r} has no address (no host:, hostname: or config.robot_name); {source} never "
            "dials a guessed <name>.local for an unpinned entry, --unpinned or not"
        )
    _refuse_changed_since_plan(entry, request)
    daemon_name = str(entry.config.get("robot_name") or DEFAULT_ROBOT_NAME)
    # a library caller's explicit robot_id= stays the registry id here too (review W6), else the entry's id
    robot_id = request.robot_id or entry.robot_id
    return RobotSelection(entry=entry, robot_id=robot_id, daemon_name=daemon_name, source=source, strict=True)


def _refuse_changed_since_plan(entry: RobotConfig, request: RobotRequest) -> None:
    """``maxim embody``'s launch connects only the entry its plan block showed (#1806 PR 2b-ii, D29): any field
    edited since (the pin, the address, the config) refuses the run rather than launch something unshown."""
    from maxim.exceptions import DeviceSelectionRefused

    planned = request.verified
    if planned is not None and DeviceEntry.from_robot_config(entry) != planned.entry:
        raise DeviceSelectionRefused(
            f"robots.yaml entry {entry.robot_id!r} changed after maxim embody checked it; run maxim embody again"
        )


def _select_legacy(robots_config: RobotsConfig, request: RobotRequest) -> RobotSelection:
    from maxim.exceptions import DeviceUnpinned

    daemon_name, source = resolve_daemon_name(request.typed_name, typed_source=request.typed_source)
    lookup = request.robot_id or daemon_name
    entry = resolve_robot_entry(robots_config, lookup)
    pins_robots = any(r.hardware_id.is_pinned for r in robots_config.robots)
    if pins_robots and not request.unpinned and (entry is None or not entry.hardware_id.is_pinned):
        what = f"robots.yaml entry {entry.robot_id!r}" if entry is not None else f"{lookup!r} ({source})"
        raise DeviceUnpinned(f"{what} is not a pinned entry, and this registry pins robots")
    if entry is not None:
        daemon_name = str(entry.config.get("robot_name") or daemon_name)
        if entry.robot_id != lookup:  # landed on the primary (or only) entry, not an exact id match (review A7)
            source = f"{source}, then the primary entry"
    # The registry id: a library caller's explicit robot_id=, else the entry's id (architecture R2: the id and the
    # daemon name are separate), else the lookup key, as before.
    robot_id = request.robot_id or (entry.robot_id if entry is not None else lookup)
    return RobotSelection(entry=entry, robot_id=robot_id, daemon_name=daemon_name, source=source, strict=pins_robots)


def resolve_connection_config(
    robots_config: RobotsConfig,
    robot_id: str | None,
    *,
    defaults: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Merge the declared config of the entry ``robot_id`` resolves to over runtime defaults.

    Matching is :func:`resolve_robot_entry`'s rule; the merge is :func:`entry_connect_config`, the one the live run
    uses (#1806 PR 1c). The live run no longer calls this function: it selects its entry with :func:`select_robot`
    first (``resolve_robot_connection``). It stays for callers that resolve by id alone. Declared keys WIN over
    ``defaults``; just the defaults when nothing matches, so a machine without a robots.yaml behaves as before.

    Pre-fix history (2026-07-31 live-smoke debugging): the selfy connect path built its controller config inline and
    silently ignored robots.yaml, while the connect-failure message told the operator to "set host: <ip> in
    robots.yaml". The merge is what makes that advice true.
    """
    return entry_connect_config(resolve_robot_entry(robots_config, robot_id), defaults)


def load_robots_config(
    config_path: str | Path | None = None,
    search_paths: list[str] | None = None,
) -> RobotsConfig:
    """Load robot configuration.

    Args:
        config_path: Explicit path to config file (overrides search).
        search_paths: Paths to search for config file.

    Returns:
        RobotsConfig instance (empty if no config file exists).

    Raises:
        RobotsConfigError: the file exists but cannot be read as a
            registry, or the data home is relative / unresolvable. Callers
            let it propagate (a robot run must fail, not run headless);
            ``maxim doctor`` reports it as a warning.
    """
    if config_path is not None:
        return RobotsConfig.from_yaml(config_path)

    found_path = find_config_file(search_paths)
    if found_path is not None:
        logger.debug("Loading robot config from: %s", found_path)
        return RobotsConfig.from_yaml(found_path)

    logger.debug("No robot config file found, using defaults")
    return RobotsConfig()


def robot_connect_timeout(default: float) -> float:
    """The robot connect timeout: ``MAXIM_ROBOT_TIMEOUT`` when set (faster headless startup), else ``default``.

    A value that is not a finite positive number raises :class:`~maxim.exceptions.InvalidConfigError` naming the
    variable (#1806 PR 0); pre-fix the bare ``float()`` raised an unexplained ``ValueError`` out of ``Maxim.__init__``.
    """
    raw = os.environ.get("MAXIM_ROBOT_TIMEOUT")
    if raw is None or not raw.strip():
        return float(default)
    refusal = f"MAXIM_ROBOT_TIMEOUT={raw!r} is not a positive number of seconds; unset it or fix it"
    try:
        value = float(raw)
    except ValueError as e:
        raise InvalidConfigError(refusal) from e
    if not math.isfinite(value) or value <= 0:
        raise InvalidConfigError(refusal)
    return value


def resolve_robot_connection(
    request: RobotRequest, media_backend: str, *, log: logging.Logger
) -> tuple[RobotSelection, str, dict[str, Any]]:
    """A live (non-simulated) run's ``(selection, robot_type, connect_config)`` from robots.yaml, read ONCE (#1806).

    :func:`select_robot` applies the run's :class:`RobotRequest` to that one read (PR 1c), so the entry the
    operator's flags chose is the entry connected. ``selection.entry`` is the matched entry or ``None``;
    ``selfy.Maxim._resolve_robot_connection`` hands it to the agentic runtime, so the connect and the body wiring read
    the same robot, and passes ``entry.hardware_id`` to the registry as ``expected_identity`` (PR 1b), so a pinned
    entry connects only to the robot it pins. A broken robots.yaml raises
    :class:`~maxim.exceptions.RobotsConfigError` and a refused selection
    :class:`~maxim.exceptions.DeviceSelectionRefused`: a robot run fails, it does not connect with defaults or run
    headless.
    """
    robots_cfg = load_robots_config()
    selection = select_robot(robots_cfg, request)
    entry = selection.entry
    robot_type = "reachy_mini"
    log.info("Connecting to Reachy Mini '%s'...", selection.robot_id)
    if entry is not None:
        log.info(
            "Robot: robots.yaml entry %r (%s), chosen by %s; daemon name %s",
            entry.robot_id,
            f"pinned {entry.hardware_id}" if entry.hardware_id.is_pinned else "UNPINNED: no identity check",
            selection.source,
            selection.daemon_name,
        )
    # Operator-declared connection config (host, connection_mode, tunnel, ...) comes from <data_home>/robots.yaml.
    # Pre-fix (2026-07-31) this path built the config inline and silently ignored the file, so the connect error's
    # own advice ("set host: <ip> in robots.yaml") did nothing: the controller fell back to mDNS and failed on hosts
    # where .local resolution is blocked. Declared keys win over the inline defaults; wiring-layer keys (body,
    # audio_localization) are filtered to the constructor's signature by connect_robot.
    connect_config = entry_connect_config(entry, {"robot_name": selection.daemon_name, "media_backend": media_backend})
    connect_config = _dial_verified_address(connect_config, request.verified)
    if entry is None and robots_cfg.robots:
        # F1: several robots, none matching and none marked primary. Never adopt a foreign robot's config or body.
        log.warning(
            "robots.yaml has %d robots, none matching id=%r and none marked primary; "
            "not guessing one. Connecting with defaults and running bodiless.",
            len(robots_cfg.robots),
            selection.robot_id,
        )
    # Honor the operator's declared `type:` (Exp 49 seam, 2026-08-04): `type: simulated` runs the FULL live stack
    # against SimulatedController, declaratively. Same entry as the connection config, so type and config always
    # come from the same robot.
    if entry is not None and entry.robot_type:
        if entry.robot_type != robot_type:
            log.info(
                "robots.yaml declares type=%s for %r — overriding default %s",
                entry.robot_type,
                selection.robot_id,
                robot_type,
            )
        robot_type = entry.robot_type
    if robot_type == "reachy_mini":
        # The file's own values passed at load; this covers the run's media_backend default when the entry does
        # not set one (or there is no entry), so a LOCAL backend never reaches a networked connect.
        connect_config = check_reachy_media(connect_config, where="the run's media_backend", error=InvalidConfigError)
    return selection, robot_type, connect_config


def _dial_verified_address(connect_config: dict[str, Any], verified: ResolvedDevice | None) -> dict[str, Any]:
    """``maxim embody``'s verified IPv4 as the address dialled first (#1806 PR 2b-ii, D29), for a networked entry the
    plan reached; a tunnel or ``localhost_only`` entry, or a plan that dialled nothing, is left as configured. The
    connect still checks the pin on its own session (§4.3): this carries the address, never the trust."""
    if verified is None or verified.address is None or verified.entry.link != "network":
        return connect_config
    return {**connect_config, "host": verified.address}


def connect_configured_robots(
    registry: RobotRegistry,
    config: RobotsConfig,
    *,
    timeout: float = 30.0,
    skip_on_failure: bool = True,
) -> dict[str, bool]:
    """Connect all robots from configuration.

    Dormant since 2026-11-25: no ``src/`` caller — the live robot runtime
    connects its one robot through ``selfy.Maxim`` and
    ``resolve_robot_entry``. It passes each entry's pin to the registry
    (#1806 PR 1b), so a pinned entry is verified here too; a refused one is
    logged and counted as not connected. Kept wired for the public
    ``maxim.hardware`` export; do not build on it.

    Args:
        registry: RobotRegistry to connect robots to.
        config: Robot configuration.
        timeout: Connection timeout per robot.
        skip_on_failure: If True, continue connecting other robots on failure.

    Returns:
        Dict mapping robot_id to connection success status.
    """
    results = {}

    for robot_config in config.robots:
        try:
            robot = registry.connect_robot(
                robot_id=robot_config.robot_id,
                robot_type=robot_config.robot_type,
                config=entry_connect_config(robot_config),  # hostname: too, as the live run (#1806 PR 1c W3)
                timeout=timeout,
                set_primary=robot_config.primary,
                expected_identity=robot_config.hardware_id,
            )
            results[robot_config.robot_id] = robot is not None

            if robot is not None:
                logger.info(
                    "Connected robot: %s (type=%s, primary=%s)",
                    robot_config.robot_id,
                    robot_config.robot_type,
                    robot_config.primary,
                )
            else:
                logger.warning("Failed to connect robot: %s", robot_config.robot_id)
                if not skip_on_failure:
                    break

        except Exception as e:
            fix = getattr(e, "fix_hint", "")  # a pinned refusal names its fix (#1806 PR 1b review W8)
            logger.error("Error connecting robot %s: %s%s", robot_config.robot_id, e, f" ({fix})" if fix else "")
            results[robot_config.robot_id] = False
            if not skip_on_failure:
                break

    return results


def setup_robots_from_config(
    config_path: str | Path | None = None,
    *,
    timeout: float = 30.0,
) -> tuple[RobotRegistry, dict[str, bool]]:
    """Convenience function to load config and connect all robots.

    Dormant since 2026-11-25: no ``src/`` caller (see
    :func:`connect_configured_robots`); kept for the public
    ``maxim.hardware`` export. Do not build on it.

    Args:
        config_path: Path to robots.yaml (uses search paths if None).
        timeout: Connection timeout per robot.

    Returns:
        Tuple of (registry, connection_results).
    """
    config = load_robots_config(config_path)
    registry = RobotRegistry()

    # Built-in controllers (the one list, RobotRegistry.register_builtin_types). Third-party robots register
    # themselves via the ``maxim.robots`` entry-point group (auto-discovered in RobotRegistry.__init__).
    registry.register_builtin_types()

    results = connect_configured_robots(registry, config, timeout=timeout)

    return registry, results
