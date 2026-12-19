"""#1806 PR 2b-i: a run that needs the robot's camera connects with it, live, or refuses (approach note §3a).

"Perception without media": ``connect(*, media_required=True)`` refuses a ``no_media`` backend (forced or configured)
before any SDK handle exists, and after ``ReachyMini(`` returns it needs a camera that yields a frame within the
liveness deadline. The flag is per call (``reconnect`` never inherits it), travels as the typed ``--require-media``
through ``RobotRequest`` -> ``selfy`` -> ``RobotRegistry``, and is replayed across a mode-switch re-exec when the
child's run mode perceives (owner D28). Everything runs against the REAL controller with the SDK faked at
``sys.modules["reachy_mini"]`` (the 1b identity tests' fixture); nothing dials and no test touches a robot.
"""

from __future__ import annotations

import argparse
import logging
import os
from unittest.mock import MagicMock

import pytest

from maxim import cli, cli_utils
from maxim.cli_parser import _build_parser
from maxim.exceptions import DeviceMediaUnavailable, DeviceSelectionRefused
from maxim.hardware.capabilities import RobotConnectionState
from maxim.hardware.config import RobotRequest, robot_request
from maxim.hardware.controller import RobotController
from maxim.hardware.devices_types import DevicePin
from maxim.hardware.reachy import controller as reachy_controller
from maxim.hardware.reachy import identity as reachy_identity
from maxim.hardware.reachy.controller import ReachyMiniController
from maxim.hardware.registry import RobotRegistry
from maxim.hardware.simulation import SimulatedController
from maxim.utils import http as maxim_http
from tests.unit.test_1806_pr1b_identity import PIN, ROBOT_IP, _mini, _pinned, _rest, sdk  # noqa: F401 (fixture)


class _Camera:
    """A camera whose ``read()`` returns its scripted frames in order, then ``None`` (or raises ``error``).

    ``open()`` models the SDK's LOCAL camera: it pulls and discards the first frame while it waits for the device
    (safety delta-7 N7-1), so a camera that yields only during ``open()`` is dead to everything after it."""

    def __init__(self, frames=(), *, error: BaseException | None = None) -> None:
        self.frames = list(frames)
        self.error = error

    def open(self) -> None:
        if self.frames:
            self.frames.pop(0)

    def read(self):
        if self.error is not None:
            raise self.error
        return self.frames.pop(0) if self.frames else None


class _Media:
    """The SDK ``MediaManager`` surface the controller reads: ``camera``, ``audio`` and ``get_frame()`` (whose
    body is the SDK's own: ``None`` without a camera, else ``camera.read()``)."""

    def __init__(self, camera: _Camera | None, *, audio: object | None = None) -> None:
        self.camera = camera
        self.audio = audio
        self.close = MagicMock()

    def get_frame(self):
        if self.camera is None:
            return None
        return self.camera.read()


FRAME = object()


def _with_camera(camera: _Camera | None, *, local_open: bool = False) -> MagicMock:
    """A fake SDK handle (the 1b ``_mini``) whose media manager carries ``camera``; ``local_open`` runs the LOCAL
    ``open()`` at construction, as ``ReachyMini(`` does."""
    mini = _mini(_rest())
    mini.media = _Media(camera, audio=object() if camera is not None else None)
    if local_open and camera is not None:
        camera.open()
    return mini


@pytest.fixture
def fast_liveness(monkeypatch):
    monkeypatch.setattr(reachy_controller, "CAMERA_LIVENESS_DEADLINE_S", 0.2)
    monkeypatch.setattr(reachy_controller, "_CAMERA_LIVENESS_POLL_S", 0.01)


@pytest.fixture
def order(monkeypatch):
    """Records whether the motion latch was cleared (it must not be on any refusal)."""
    seen: list[str] = []
    monkeypatch.setattr(ReachyMiniController, "_clear_latch_after_connect", lambda self: seen.append("latch"))
    return seen


def _required(sdk, ctl, mini):  # noqa: F811 - the fixture is a parameter here
    sdk.mod.ReachyMini.return_value = mini
    return ctl.connect(timeout=2.0, media_required=True)


# ─── before any SDK handle: no_media is refused, never forced ───


def test_a_pinned_tunnel_with_no_wlan_ip_refuses_before_reachymini(sdk, monkeypatch, order):  # noqa: F811
    """The red gate in §3a: a tunnel entry whose daemon reports no wlan_ip, in a perception run, without
    --no-media, refuses before ``ReachyMini(`` (the connect would otherwise force no_media)."""
    monkeypatch.setattr(ReachyMiniController, "_start_ssh_tunnel", lambda self, timeout=10.0: True)
    monkeypatch.setattr(ReachyMiniController, "_stop_ssh_tunnel", lambda self: None)
    sdk.rest = [_rest(wlan_ip=None)]
    ctl = _pinned(tunnel=True)
    with pytest.raises(DeviceMediaUnavailable, match="no wlan_ip"):
        _required(sdk, ctl, _with_camera(_Camera([FRAME])))
    sdk.mod.ReachyMini.assert_not_called()
    assert order == [] and ctl.state.connection_state is RobotConnectionState.ERROR


def test_a_wlan_ip_that_does_not_verify_refuses_rather_than_dropping_the_camera(sdk, caplog):  # noqa: F811
    sdk.rest = [_rest(wlan_ip="10.42.0.8"), _rest(hardware_id="fedcba9876543210")]
    ctl = _pinned()
    with caplog.at_level(logging.WARNING), pytest.raises(DeviceMediaUnavailable, match="drop --require-media"):
        _required(sdk, ctl, _with_camera(_Camera([FRAME])))
    sdk.mod.ReachyMini.assert_not_called()
    assert "releases the camera" not in caplog.text  # refused before the forced-no_media WARNING: nothing released


@pytest.mark.parametrize("pinned", [True, False])
@pytest.mark.parametrize("tunnel", [True, False])
def test_a_configured_no_media_is_refused_before_anything_is_dialled(sdk, monkeypatch, pinned, tunnel):  # noqa: F811
    """A configured no_media is not a grant (G1), and it is a fact of the entry: refused before the tunnel, the REST
    probe or any SDK handle (architecture R-SF4)."""
    started: list[bool] = []
    monkeypatch.setattr(ReachyMiniController, "_start_ssh_tunnel", lambda self, timeout=10.0: started.append(True))
    make = _pinned if pinned else (lambda **kw: ReachyMiniController(host=ROBOT_IP, **kw))
    ctl = make(media_backend="no_media", tunnel=tunnel)
    with pytest.raises(DeviceMediaUnavailable, match="sets media_backend: no_media"):
        _required(sdk, ctl, _with_camera(_Camera([FRAME])))
    sdk.mod.ReachyMini.assert_not_called()
    assert sdk.rest_reads == 0 and started == [] and ctl.state.connection_state is RobotConnectionState.ERROR


def test_an_unpinned_tunnel_refuses_rather_than_forcing_no_media(sdk, monkeypatch, order):  # noqa: F811
    stopped: list[bool] = []
    monkeypatch.setattr(ReachyMiniController, "_start_ssh_tunnel", lambda self, timeout=10.0: True)
    monkeypatch.setattr(ReachyMiniController, "_stop_ssh_tunnel", lambda self: stopped.append(True))
    ctl = ReachyMiniController(host=ROBOT_IP, tunnel=True)
    with pytest.raises(DeviceMediaUnavailable, match="unpinned SSH tunnel"):
        _required(sdk, ctl, _with_camera(_Camera([FRAME])))
    sdk.mod.ReachyMini.assert_not_called()
    assert stopped and order == [] and ctl.state.connection_state is RobotConnectionState.ERROR


def test_a_proxy_that_would_force_no_media_refuses(sdk, monkeypatch):  # noqa: F811
    monkeypatch.setattr(reachy_identity, "media_proxy_reason", lambda: "a proxy is configured (unit test)")
    with pytest.raises(DeviceMediaUnavailable, match="a proxy is configured"):
        _required(sdk, _pinned(), _with_camera(_Camera([FRAME])))
    sdk.mod.ReachyMini.assert_not_called()


def test_a_carried_release_that_cannot_be_re_acquired_refuses(sdk, monkeypatch):  # noqa: F811
    """E2 on a first connect: the release this controller carries could not be undone, which would force no_media."""

    def refuse(*_a, **_k):
        raise maxim_http.HTTPConnectionError("unit test: no answer")

    monkeypatch.setattr(maxim_http, "fetch_url", refuse)
    ctl = _pinned()
    ctl._media_released_by_connect = True
    with pytest.raises(DeviceMediaUnavailable, match="could not be re-acquired"):
        _required(sdk, ctl, _with_camera(_Camera([FRAME])))
    sdk.mod.ReachyMini.assert_not_called()


# ─── after ReachyMini( returns: the postcondition and liveness ───


@pytest.mark.parametrize("pinned", [True, False])
def test_a_session_without_a_camera_refuses_through_the_normal_cleanup(sdk, pinned, order):  # noqa: F811
    """The SDK picks NO_MEDIA unforced too (the daemon reports no_media): a handle without a camera is refused,
    typed (never False), with the handle dropped and the latch never cleared."""
    ctl = _pinned() if pinned else ReachyMiniController(host=ROBOT_IP)
    with pytest.raises(DeviceMediaUnavailable, match="without a camera"):
        _required(sdk, ctl, _with_camera(None))
    sdk.mod.ReachyMini.assert_called_once()
    assert ctl._mini is None and order == []
    assert ctl.state.connection_state is RobotConnectionState.ERROR


def test_the_cleanup_re_acquires_a_release_this_connect_made(sdk):  # noqa: F811
    """N3: the check runs after the release is recorded, so the failed connect undoes it."""
    mini = _with_camera(None)
    mini.media_released = True  # REST said media_released: false; the SDK handle released it
    ctl = _pinned()
    with pytest.raises(DeviceMediaUnavailable):
        _required(sdk, ctl, mini)
    assert mini.acquire_media.call_count == 1


def test_a_local_camera_that_yields_only_during_open_fails_liveness(sdk, fast_liveness):  # noqa: F811
    """N7-1: LOCAL's open() already pulled and discarded the only frame, so get_frame() never returns one."""
    with pytest.raises(DeviceMediaUnavailable, match="no frame within"):
        _required(sdk, _pinned(), _with_camera(_Camera([FRAME]), local_open=True))


def test_a_webrtc_producer_with_no_frames_fails_liveness(sdk, fast_liveness):  # noqa: F811
    with pytest.raises(DeviceMediaUnavailable, match="no frame within"):
        _required(sdk, ReachyMiniController(host=ROBOT_IP), _with_camera(_Camera([])))


def test_any_get_frame_exception_counts_as_no_camera(sdk):  # noqa: F811
    """N7-2: e.g. a caps mismatch in reshape raises ValueError; it is typed, chained, and never escapes raw."""
    with pytest.raises(DeviceMediaUnavailable, match="ValueError") as raised:
        _required(sdk, _pinned(), _with_camera(_Camera(error=ValueError("cannot reshape"))))
    assert isinstance(raised.value.__cause__, ValueError)


@pytest.mark.parametrize("pinned", [True, False])
def test_a_live_camera_connects(sdk, pinned, order):  # noqa: F811
    ctl = _pinned() if pinned else ReachyMiniController(host=ROBOT_IP)
    assert _required(sdk, ctl, _with_camera(_Camera([None, FRAME]))) is True  # a frame on the second poll
    assert order == ["latch"] and ctl.state.connection_state is RobotConnectionState.CONNECTED


def test_the_requirement_holds_for_one_call_only(sdk):  # noqa: F811
    """safety delta-5 N2: never instance state, so a later connect (reconnect's) is not held to it."""
    ctl = ReachyMiniController(host=ROBOT_IP, media_backend="no_media")
    with pytest.raises(DeviceMediaUnavailable):
        _required(sdk, ctl, _with_camera(None))
    assert ctl._media_required_now is False
    sdk.mod.ReachyMini.return_value = _with_camera(None)
    assert ctl.connect(timeout=2.0) is True  # the same no_media config, without the requirement


def test_without_the_requirement_a_forced_no_media_still_connects(sdk):  # noqa: F811
    sdk.rest = [_rest(wlan_ip=None)]
    sdk.mod.ReachyMini.return_value = _with_camera(None)
    assert _pinned().connect(timeout=2.0) is True
    assert sdk.mod.ReachyMini.call_args.kwargs["media_backend"] == "no_media"


# ─── the other controllers and the registry ───


def test_the_simulated_controller_refuses_a_camera_it_does_not_have():
    with pytest.raises(DeviceMediaUnavailable, match="video stream disabled"):
        SimulatedController(video_enabled=False).connect(media_required=True)
    assert SimulatedController().connect(media_required=True) is True


class _OldPlugin(SimulatedController):
    """A plugin controller written before the keyword existed."""

    connects = 0

    def connect(self, timeout: float = 30.0) -> bool:  # type: ignore[override]
        type(self).connects += 1
        return True


@pytest.fixture
def registry():
    """A fresh registry singleton with the simulated type (as tests/unit/test_robot_registry.py)."""
    RobotRegistry.reset_instance()
    reg = RobotRegistry()
    reg.register_controller_type("simulated", SimulatedController)
    yield reg
    RobotRegistry.reset_instance()


class _KwargsPlugin(_OldPlugin):
    """A forward-compat ``**kwargs`` connect, which would silently drop the requirement."""

    def connect(self, timeout: float = 30.0, **kwargs) -> bool:  # type: ignore[override]
        type(self).connects += 1
        return True


class _BlindPlugin(SimulatedController):
    """A plugin that takes the keyword but does not connect."""

    def connect(self, timeout: float = 30.0, *, media_required: bool = False) -> bool:
        return False


@pytest.mark.parametrize("plugin", [_OldPlugin, _KwargsPlugin])
def test_the_registry_refuses_a_controller_that_does_not_declare_the_requirement(registry, monkeypatch, plugin):
    """The twin of the pin parameter rule: declared by name, never **kwargs, and checked before anything is built."""
    built: list[bool] = []
    monkeypatch.setattr(
        plugin, "__init__", lambda self, *a, **k: (built.append(True), SimulatedController.__init__(self))[1]
    )
    registry.register_controller_type("plugin", plugin)
    plugin.connects = 0
    with pytest.raises(DeviceMediaUnavailable, match="does not declare media_required"):
        registry.connect_robot("p", "plugin", media_required=True)
    assert plugin.connects == 0 and built == [] and registry.get_robot("p") is None
    assert registry.connect_robot("p", "plugin") is not None  # without it, the plugin connects as before
    registry.disconnect_robot("p")


def test_a_required_connect_never_returns_no_robot(registry):
    """§3a (2b-i review, all three lenses): a required connect that does not connect raises; it never returns None,
    so no caller (selfy, open_controller, a script) can go headless without the camera."""
    from maxim.exceptions import DeviceConfigRefused, DeviceUnreachable

    registry.register_controller_type("blind", _BlindPlugin)
    with pytest.raises(DeviceUnreachable, match="does not run headless"):
        registry.connect_robot("b", "blind", media_required=True)
    assert registry.connect_robot("b", "blind") is None  # unchanged without the requirement
    with pytest.raises(DeviceConfigRefused, match="not a registered controller type"):
        registry.connect_robot("x", "nonesuch", media_required=True)
    assert registry.connect_robot("s", "simulated", media_required=True) is not None
    with pytest.raises(DeviceConfigRefused, match="already connected as type"):
        registry.connect_robot("s", "blind", media_required=True)
    registry.disconnect_robot("s")


def test_the_registry_passes_the_requirement_and_refuses_an_unguaranteed_reuse(registry, monkeypatch):
    seen: list[bool] = []
    real = SimulatedController.connect

    def connect(self, timeout=30.0, *, media_required=False):
        seen.append(media_required)
        return real(self, timeout, media_required=media_required)

    monkeypatch.setattr(SimulatedController, "connect", connect)
    assert registry.connect_robot("s", "simulated") is not None
    with pytest.raises(DeviceMediaUnavailable, match="already connected without the camera guarantee"):
        registry.connect_robot("s", "simulated", media_required=True)
    registry.disconnect_robot("s")
    assert registry.connect_robot("s", "simulated", media_required=True) is not None
    assert registry.connect_robot("s", "simulated", media_required=True) is not None  # a guaranteed reuse
    assert seen == [False, True]
    registry.disconnect_robot("s")


def test_the_base_contract_names_the_keyword():
    import inspect

    assert (
        inspect.signature(RobotController.connect).parameters["media_required"].kind is inspect.Parameter.KEYWORD_ONLY
    )


# ─── the typed flag: request, runtime, validation, re-exec (D28) ───


def _args(*argv: str) -> argparse.Namespace:
    return _build_parser().parse_args(list(argv))


@pytest.mark.parametrize(
    "argv, env",
    [
        (["--device", "bob"], {}),
        (["--robot-name", "reachy_mini"], {}),
        ([], {"MAXIM_DEVICE": "bob"}),
        ([], {}),  # the bare launch, `maxim --mode live --require-media`: the most common one
    ],
)
def test_the_flag_travels_in_the_request_from_every_source(monkeypatch, argv, env):
    monkeypatch.delenv("MAXIM_DEVICE", raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    request = cli._robot_request_from_args(_args(*argv, "--mode", "exploration", "--require-media"))
    assert request.media_required is True and "--require-media" in request.describe()
    assert cli._robot_request_from_args(_args(*argv)).media_required is False
    assert robot_request().media_required is False


def test_the_runtime_hands_the_requirement_to_the_registry(monkeypatch):
    from maxim.embodied_runtime import selfy
    from maxim.runtime.capabilities import RuntimeCapabilities

    seen: dict = {}

    class _Registry:
        def connect_robot(self, **kw):
            seen.update(kw)
            return None

    monkeypatch.setattr(selfy.Maxim, "_resolve_robot_connection", lambda self, mb: ("bot", "reachy_mini", {}))
    monkeypatch.setattr(selfy, "_robot_registry", _Registry())
    run = selfy.Maxim.__new__(selfy.Maxim)
    run.log = logging.getLogger("test_1806_pr2b")
    run._capabilities = RuntimeCapabilities()
    run._resolved_robot_config = None
    run.mode = "live"
    run._connect_robot("default", 5.0)
    assert seen["media_required"] is False  # the class default: a __new__-built runtime requires nothing
    run._robot_request = RobotRequest(device="bot", media_required=True)
    run.mode = "sleep"  # D28 as amended: the grant is carried, not enforced, outside a perception mode
    run._connect_robot("default", 5.0)
    assert seen["media_required"] is False
    run.mode = "live"
    with pytest.raises(DeviceSelectionRefused, match="never falls back to headless"):
        run._connect_robot("default", 5.0)  # this fake registry returns no robot: the runtime still refuses
    assert seen["media_required"] is True


def _bare_host(mode=None):
    """A host with only ConnectionMixin: the refusals are measured there, not in the coverage-excluded selfy.py."""
    from maxim.embodied_runtime.connection import ConnectionMixin

    host = type("_Host", (ConnectionMixin,), {})()
    if mode is not None:
        host.mode = mode
    return host


@pytest.mark.parametrize(
    "mode, media_required, required",
    [
        ("live", True, True),
        ("exploration", True, True),
        ("sleep", True, False),  # D28 as amended: carried, not enforced, outside a perception mode
        ("live", False, False),
        (None, True, False),  # a host with no mode never perceives
    ],
)
def test_camera_required_is_the_grant_in_a_perception_mode(mode, media_required, required):
    host = _bare_host(mode)
    host._robot_request = RobotRequest(device="bot", media_required=media_required)
    assert host._camera_required() is required


def test_the_mixin_class_defaults_require_nothing_and_select_nothing():
    host = _bare_host("live")
    assert host._robot_request.media_required is False and host._robot_selection is None
    host._refuse_headless_fallback()  # the legacy headless fallback stays open


def test_headless_fallback_refuses_a_strict_selection_first():
    from maxim.hardware.config import RobotSelection

    host = _bare_host("live")
    host._robot_request = RobotRequest(device="bot", media_required=True)
    host._robot_selection = RobotSelection(
        entry=None, robot_id="bot", daemon_name="bot", source="--device", strict=True
    )
    with pytest.raises(DeviceSelectionRefused, match=r"'bot' \(chosen by --device\) did not connect"):
        host._refuse_headless_fallback()
    host._robot_selection = RobotSelection(entry=None, robot_id="bot", daemon_name="bot", source="legacy")
    with pytest.raises(DeviceSelectionRefused, match=r"this 'live' run requires its camera"):
        host._refuse_headless_fallback()
    host.mode = "sleep"
    host._refuse_headless_fallback()  # neither rule holds: headless stays allowed


@pytest.mark.parametrize(
    "argv, refused",
    [
        (["--mode", "exploration", "--require-media"], None),
        (["--mode", "sleep", "--require-media"], None),
        (["--require-media"], "explicit embodied --mode"),
        (["--mode", "agentic", "--require-media"], "explicit embodied --mode"),
        (["--sim", "x", "--mode", "exploration", "--require-media"], "--sim"),
        (["--mode", "live", "--require-media", "--list-models"], "--list-models"),
        (["--mode", "agentic"], None),
    ],
)
def test_the_flag_is_refused_where_no_robot_connect_would_honour_it(argv, refused, capsys):
    rc = cli._preflight_args(_args(*argv), argv)
    if refused is None:
        assert rc is None
    else:
        assert rc == 2 and refused in capsys.readouterr().err


def test_the_preflight_still_refuses_the_grant_and_seeds(monkeypatch):
    seeds: list[int] = []
    monkeypatch.setattr("maxim.utils.seeding.seed_all", seeds.append)
    assert cli._preflight_args(_args("--operational-mode", "active"), ["--operational-mode", "active"]) == 2
    assert cli._preflight_args(_args("--seed", "7"), ["--seed", "7"]) is None and seeds == [7]


def _reexec(monkeypatch, args, mode: str) -> list[str]:
    captured: dict = {}
    monkeypatch.setattr(os, "execve", lambda exe, argv, env: captured.update(argv=argv))
    cli_utils.reexec_with_mode(args, mode=mode)
    return list(captured["argv"])


@pytest.mark.parametrize("mode", ["live", "exploration", "sleep", "train", "reflection"])
def test_a_re_exec_replays_the_typed_grant_into_every_embodied_child(monkeypatch, mode):
    """D28 as amended (owner, 2026-12-10): "granted means typed"; the child enforces it by its own mode."""
    args = _args("--device", "bob", "--mode", "exploration", "--require-media")
    assert "--require-media" in _reexec(monkeypatch, args, mode)
    assert "--require-media" not in _reexec(monkeypatch, _args("--device", "bob", "--mode", "exploration"), mode)


def test_an_agentic_child_is_not_handed_a_grant_it_would_refuse(monkeypatch, capsys):
    """delta-1 review: live -> agentic is an allowed switch; the agentic child must launch, not exit 2."""
    parent = _args("--device", "bob", "--mode", "live", "--require-media")
    argv = _reexec(monkeypatch, parent, "agentic")[3:]
    assert "--require-media" not in argv
    assert cli._preflight_args(_build_parser().parse_args(argv), argv) is None


def test_a_live_sleep_live_chain_stays_strict(monkeypatch):
    """The review's two-hop case: each child is parsed from the argv its parent re-execs with, as the real child is."""
    parent = _args("--device", "bob", "--mode", "live", "--require-media")
    child = _build_parser().parse_args(_reexec(monkeypatch, parent, "sleep")[3:])
    assert (child.mode, child.require_media) == ("sleep", True)
    grandchild = _build_parser().parse_args(_reexec(monkeypatch, child, "live")[3:])
    assert (grandchild.mode, grandchild.require_media) == ("live", True)
    assert cli._robot_request_from_args(grandchild).media_required is True


def test_open_controller_passes_the_requirement(monkeypatch, caplog):
    from maxim.devices import _read
    from maxim.hardware.config import RobotConfig, RobotSelection

    seen: dict = {}
    entry = RobotConfig("rosie", "reachy_mini", hardware_id=DevicePin(PIN))

    class _Registry:
        def connect_robot(self, **kw):
            seen.update(kw)
            return object()

    monkeypatch.setattr(_read, "_registry", lambda: _Registry())
    monkeypatch.setattr(
        "maxim.hardware.config.resolve_robot_connection",
        lambda request, mb, log: (RobotSelection(entry, "rosie", "reachy_mini", "test"), "reachy_mini", {}),
    )
    with caplog.at_level(logging.WARNING, logger="maxim.devices._read"):
        _read.open_controller("rosie", media_required=True)
    assert seen["media_required"] is True and "media is not required" not in caplog.text
    _read.open_controller("rosie")
    assert seen["media_required"] is False and "media is not required" in caplog.text
