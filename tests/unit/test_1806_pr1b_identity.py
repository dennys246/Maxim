"""#1806 PR 1b-i: a robots.yaml entry that pins ``hardware_id:`` connects only to the robot it pins.

The approach note's §4.1 (the registry contract), §4.3 (the controller's three steps and the divergence path) and
§4.5 (an identity failure on a mid-run reconnect ends the run), through the REAL ``ReachyMiniController`` and
``RobotRegistry``. The network is faked at the probe's seams (the REST status read, the TCP check, the SDK version)
and the SDK at ``sys.modules["reachy_mini"]``; nothing here dials, and no test touches a robot.
"""

from __future__ import annotations

import logging
import subprocess
import sys
import threading
from unittest.mock import MagicMock, patch

import pytest

from maxim.exceptions import (
    DeviceConfigRefused,
    DeviceConnectRefused,
    DeviceIdentityDivergence,
    DeviceIdentityError,
    DeviceIdentityMismatch,
    DeviceIdentityUnreported,
    DeviceIdentityUnverified,
    DeviceLocalRefused,
    DeviceMediaUnavailable,
    DeviceUnreachable,
    InvalidConfigError,
    RobotsConfigError,
)
from maxim.hardware.capabilities import RobotConnectionState
from maxim.hardware.controller import RobotController
from maxim.hardware.devices_types import DevicePin
from maxim.hardware.reachy import identity as reachy_identity
from maxim.hardware.reachy import probe as reachy_probe
from maxim.hardware.reachy.controller import ReachyMiniController
from maxim.hardware.simulation import SimulatedController
from maxim.hardware.registry import RobotRegistry
from maxim.utils import http as maxim_http

PIN = "0123456789abcdef"
OTHER = "fedcba9876543210"
ROBOT_IP = "10.42.0.7"


def _rest(**over) -> dict:
    """A running hardware daemon's ``/api/daemon/status`` for the pinned robot at ``ROBOT_IP``."""
    status = {
        "state": "running",
        "version": "1.8.3",
        "hardware_id": PIN,
        "wlan_ip": ROBOT_IP,
        "simulation_enabled": False,
        "mockup_sim_enabled": False,
        "media_released": False,
    }
    status.update(over)
    return status


class _Session:
    """The SDK session's client: ``get_status(wait=True)`` returns the next scripted status or raises."""

    def __init__(self, status) -> None:
        self.status = status
        self.calls: list[dict] = []

    def get_status(self, wait=True, timeout=5.0):
        self.calls.append({"wait": wait, "timeout": timeout})
        if isinstance(self.status, BaseException):
            raise self.status
        return self.status

    def disconnect(self) -> None:
        pass


def _mini(session_status, *, released: bool = False) -> MagicMock:
    mini = MagicMock()
    mini.client = _Session(session_status)
    mini.media.camera = None
    mini.media.audio = None
    mini.media_released = released
    mini.acquire_media.side_effect = lambda: setattr(mini, "media_released", False)
    return mini


@pytest.fixture
def sdk(monkeypatch):
    """The fake SDK module and the probe seams; ``sdk.rest`` is the REST status sequence (one per probe)."""

    class _Sdk:
        rest: list = [_rest()]
        rest_reads = 0
        mod = MagicMock()

    state = _Sdk()
    state.rest = [_rest()]

    def read(*_a, **_k):
        index = min(state.rest_reads, len(state.rest) - 1)
        state.rest_reads += 1
        status = state.rest[index]
        if status is None:
            raise reachy_probe.DaemonStatusUnreadable("unit test: no status")
        return dict(status)

    monkeypatch.setattr(reachy_probe, "read_daemon_status", read)
    monkeypatch.setattr(reachy_probe, "installed_sdk_version", lambda: (1, 8))
    monkeypatch.setattr(reachy_probe, "tcp_connect_error", lambda *_a, **_k: None)
    monkeypatch.setattr(maxim_http, "configured_proxies", lambda: [])
    monkeypatch.setattr(maxim_http, "sdk_client_proxies", lambda ws_url, http_url: maxim_http.ClientProxies())
    monkeypatch.setattr(ReachyMiniController, "_probe_state_shape", lambda self: None)
    # every TCP check above reads open, so the pre-tunnel check (E6) is told the port is free unless a test says so
    monkeypatch.setattr(ReachyMiniController, "_tunnel_port_taken", staticmethod(lambda: False))
    monkeypatch.setitem(sys.modules, "reachy_mini", state.mod)
    return state


def _pinned(**kw) -> ReachyMiniController:
    kw.setdefault("host", ROBOT_IP)
    return ReachyMiniController(expected_identity=DevicePin(PIN), **kw)


def _connect(sdk, ctl, mini):
    sdk.mod.ReachyMini.return_value = mini
    return ctl.connect(timeout=2.0)


# ─────────────────────────────────────────────────────────────────────────────
# The controller: §4.3 steps 1-3
# ─────────────────────────────────────────────────────────────────────────────


def test_a_pinned_connect_verifies_the_session_and_dials_the_literal(sdk):
    ctl = _pinned()
    mini = _mini(_rest())
    assert _connect(sdk, ctl, mini) is True
    kwargs = sdk.mod.ReachyMini.call_args.kwargs
    assert (kwargs["host"], kwargs["connection_mode"], kwargs["media_backend"]) == (ROBOT_IP, "network", "default")
    assert mini.client.calls == [{"wait": True, "timeout": 2.0}]
    assert ctl.verified_identity() == DevicePin(PIN)
    assert ctl.is_connected()


def test_a_name_host_is_dialled_at_its_verified_literal_not_re_resolved(sdk, monkeypatch):
    """PR 0 review A9: the SDK dials what the probe verified, never a name it would resolve again."""
    monkeypatch.setattr(reachy_probe, "resolve_ipv4", lambda name, timeout: ROBOT_IP)
    ctl = _pinned(host="reachy.lan")
    assert _connect(sdk, ctl, _mini(_rest())) is True
    assert sdk.mod.ReachyMini.call_args.kwargs["host"] == ROBOT_IP


@pytest.mark.parametrize(
    "rest, error, needle",
    [
        (_rest(hardware_id=OTHER), DeviceIdentityMismatch, "identity mismatch"),
        (_rest(hardware_id=None), DeviceIdentityUnreported, "identity not reported"),
        (_rest(simulation_enabled=True), DeviceIdentityMismatch, "hardware backend"),
        (_rest(mockup_sim_enabled=True), DeviceIdentityMismatch, "hardware backend"),
        (_rest(simulation_enabled=None), DeviceIdentityMismatch, "hardware backend"),
        (_rest(state="starting"), DeviceUnreachable, "not 'running'"),
        (None, DeviceUnreachable, "status unreadable"),
    ],
)
def test_step_1_refuses_before_any_sdk_handle_exists(sdk, rest, error, needle):
    sdk.rest = [rest]
    ctl = _pinned()
    with pytest.raises(error, match=needle):
        _connect(sdk, ctl, _mini(_rest()))
    sdk.mod.ReachyMini.assert_not_called()
    assert ctl.verified_identity() == DevicePin.UNPINNED
    assert ctl.state.connection_state == RobotConnectionState.ERROR


def test_an_unreachable_pinned_robot_raises_rather_than_returning_false(sdk, monkeypatch):
    monkeypatch.setattr(reachy_probe, "tcp_connect_error", lambda *_a, **_k: "connection refused")
    with pytest.raises(DeviceUnreachable, match="unreachable"):
        _connect(sdk, _pinned(), _mini(_rest()))


def test_a_proxy_the_sdk_would_use_refuses_before_any_sdk_handle_exists(sdk, monkeypatch):
    """1b-ii §4.2: asked per URL, after the probe; NO_PROXY covering the robot is honoured (next test)."""
    monkeypatch.setattr(
        maxim_http,
        "sdk_client_proxies",
        lambda ws_url, http_url: maxim_http.ClientProxies(proxied=("requests -> http://p:3128",)),
    )
    with pytest.raises(DeviceLocalRefused, match=f"NO_PROXY={ROBOT_IP}"):  # the real rule (#1806 PR 3, DW2-1)
        _connect(sdk, _pinned(), _mini(_rest()))
    sdk.mod.ReachyMini.assert_not_called()


def test_a_proxy_exempted_by_no_proxy_connects_but_without_media(sdk, monkeypatch, caplog):
    """The control path is direct, so the connect goes on; media needs NO proxy configured at all (R4-2)."""
    monkeypatch.setattr(maxim_http, "configured_proxies", lambda: ["HTTPS_PROXY"])
    with caplog.at_level(logging.WARNING, logger="maxim.hardware.reachy.controller"):
        assert _connect(sdk, _pinned(), _mini(_rest())) is True
    assert sdk.mod.ReachyMini.call_args.kwargs["media_backend"] == "no_media"
    assert any("a proxy is configured" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("host", ["127.0.0.1", "169.254.1.2", "0.0.0.0", "224.0.0.251"])
def test_a_networked_pinned_entry_never_dials_a_non_robot_address(sdk, monkeypatch, host):
    with pytest.raises(DeviceConfigRefused, match="pinned robot"):
        _connect(sdk, _pinned(host=host), _mini(_rest()))
    sdk.mod.ReachyMini.assert_not_called()


def test_a_session_reporting_another_robot_is_a_divergence_that_never_touches_its_media(sdk, caplog):
    """§4.3 step 4 (D1): REST said the pin, the session did not, so it is ANOTHER daemon. No re-acquire, the
    carried ownership snapshot is restored, and the ERROR names what that daemon received and the recovery."""
    ctl = _pinned(media_backend="no_media")
    ctl._media_released_by_connect = True  # carried from an earlier connect of the pinned robot
    mini = _mini(_rest(hardware_id=OTHER, wlan_ip="10.42.0.99"), released=True)
    with caplog.at_level(logging.ERROR, logger="maxim.hardware.reachy.controller"):
        with pytest.raises(DeviceIdentityDivergence, match="did not"):
            _connect(sdk, ctl, mini)
    mini.acquire_media.assert_not_called()
    mini.media.close.assert_called_once()
    assert ctl._mini is None and ctl._media_released_by_connect is True
    assert ctl.verified_identity() == DevicePin.UNPINNED
    text = " ".join(r.getMessage() for r in caplog.records)
    assert "SetAutomaticBodyYaw(False)" in text and "POST http://10.42.0.99:8000/api/media/acquire" in text


def test_a_divergence_restores_the_pre_connect_ownership_rather_than_claiming_the_other_daemons_release(sdk):
    """E1: the release this connect's SDK made was on the OTHER daemon. Kept as ours, the next connect to the
    pinned robot would re-acquire a release it never made there."""
    ctl = _pinned(media_backend="no_media")
    assert ctl._media_released_by_connect is False
    mini = _mini(_rest(hardware_id=OTHER), released=True)  # REST said media_released: false, the SDK released
    with pytest.raises(DeviceIdentityDivergence):
        _connect(sdk, ctl, mini)
    assert ctl._media_released_by_connect is False
    mini.acquire_media.assert_not_called()


def test_the_session_is_checked_before_the_auto_yaw_assert_and_the_latch_clear(sdk, monkeypatch):
    order: list[str] = []
    real = reachy_identity.session_outcome

    def session(*a, **k):
        order.append("session")
        return real(*a, **k)

    monkeypatch.setattr(reachy_identity, "session_outcome", session)
    monkeypatch.setattr(ReachyMiniController, "_assert_auto_yaw_off", lambda self: order.append("yaw") or True)
    monkeypatch.setattr(ReachyMiniController, "_clear_latch_after_connect", lambda self: order.append("latch"))
    assert _connect(sdk, _pinned(), _mini(_rest())) is True
    assert order == ["session", "yaw", "latch"]


def test_a_session_without_identity_on_our_own_daemon_is_unreported_and_cleans_up_normally(sdk):
    """D2: the re-probe still reports the pin and the session's own fields equal step 1's: our robot, an old
    daemon. The normal cleanup honours THIS connect's media release."""
    ctl = _pinned(media_backend="no_media")
    mini = _mini(_rest(hardware_id=None), released=True)
    with pytest.raises(DeviceIdentityUnreported, match="identity not reported by the SDK session"):
        _connect(sdk, ctl, mini)
    assert mini.acquire_media.call_count == 1  # this connect released it (REST said media_released: false)
    assert ctl._mini is None


def test_a_session_without_identity_whose_fields_differ_is_a_divergence(sdk):
    mini = _mini(_rest(hardware_id=None, version="1.8.2"))
    with pytest.raises(DeviceIdentityDivergence):
        _connect(sdk, _pinned(), mini)
    mini.acquire_media.assert_not_called()


def test_a_session_timeout_with_the_pin_still_on_rest_is_unreachable(sdk):
    with pytest.raises(DeviceUnreachable, match="no status could be read"):
        _connect(sdk, _pinned(), _mini(TimeoutError("Status not received in time.")))


def test_a_session_timeout_where_rest_no_longer_reports_the_pin_is_a_divergence(sdk):
    sdk.rest = [_rest(), _rest(hardware_id=OTHER)]
    with pytest.raises(DeviceIdentityDivergence):
        _connect(sdk, _pinned(), _mini(TimeoutError("Status not received in time.")))


def test_a_raw_sdk_failure_is_wrapped_typed_and_never_returns_false(sdk):
    sdk.mod.ReachyMini.side_effect = ConnectionError("Lost connection with the server.")
    ctl = _pinned()
    with pytest.raises(DeviceUnreachable) as info:
        ctl.connect(timeout=2.0)
    assert isinstance(info.value.__cause__, ConnectionError)
    assert ctl._mini is None


def test_verified_identity_is_reset_by_disconnect_and_by_the_next_connect(sdk):
    ctl = _pinned()
    assert _connect(sdk, ctl, _mini(_rest())) is True
    ctl.disconnect()
    assert ctl.verified_identity() == DevicePin.UNPINNED
    assert _connect(sdk, ctl, _mini(_rest())) is True
    sdk.rest = [_rest(hardware_id=OTHER)]
    with pytest.raises(DeviceIdentityMismatch):
        _connect(sdk, ctl, _mini(_rest()))
    assert ctl.verified_identity() == DevicePin.UNPINNED


# ─── the media rule (1b-ii: wlan_ip re-probe, E4, proxies) ───


def test_a_differing_wlan_ip_that_re_probes_as_the_pin_keeps_the_media(sdk):
    """1b-ii §4.3 step 1: wired, Tailscale or a second interface: REST at wlan_ip reports the same pin."""
    sdk.rest = [_rest(wlan_ip="10.42.0.99")]
    ctl = _pinned()
    assert _connect(sdk, ctl, _mini(_rest(wlan_ip="10.42.0.99"))) is True
    assert sdk.mod.ReachyMini.call_args.kwargs["media_backend"] == "default"
    assert sdk.rest_reads == 2  # step 1 at the dialled literal, then the re-probe at wlan_ip


@pytest.mark.parametrize(
    "rest_at_wlan_ip",
    [_rest(wlan_ip="10.42.0.99", hardware_id=OTHER), _rest(wlan_ip="10.42.0.99", simulation_enabled=True), None],
)
def test_a_wlan_ip_that_does_not_verify_forces_media_off(sdk, caplog, rest_at_wlan_ip):
    sdk.rest = [_rest(wlan_ip="10.42.0.99"), rest_at_wlan_ip]
    ctl = _pinned()
    with caplog.at_level(logging.WARNING, logger="maxim.hardware.reachy.controller"):
        assert _connect(sdk, ctl, _mini(_rest(wlan_ip="10.42.0.99"))) is True
    assert sdk.mod.ReachyMini.call_args.kwargs["media_backend"] == "no_media"
    assert ctl._media_backend == "default"  # per connect only (E2): the configured backend is never rewritten
    assert any("daemon-wide" in r.getMessage() for r in caplog.records)


def test_no_wlan_ip_forces_media_off_without_probing_anything(sdk, monkeypatch, caplog):
    """E4: signalling would go to THIS host's :8443; and there is no address to re-probe (never a lookup of "None")."""
    targets: list[str] = []
    real = reachy_probe.probe_daemon

    def spy(target, **kw):
        targets.append(target)
        return real(target, **kw)

    monkeypatch.setattr(reachy_probe, "probe_daemon", spy)
    sdk.rest = [_rest(wlan_ip=None)]
    with caplog.at_level(logging.WARNING, logger="maxim.hardware.reachy.controller"):
        assert _connect(sdk, _pinned(), _mini(_rest(wlan_ip=None))) is True
    assert sdk.mod.ReachyMini.call_args.kwargs["media_backend"] == "no_media"
    assert targets == [ROBOT_IP]
    assert any("reports no wlan_ip" in r.getMessage() for r in caplog.records)  # the reason, not "'None' is not IPv4"


def test_a_pinned_tunnel_keeps_media_only_when_its_wlan_ip_verifies(sdk, monkeypatch):
    """The tunnel carries :8000 only; WebRTC goes to wlan_ip directly, so wlan_ip must re-probe as the pin."""
    monkeypatch.setattr(ReachyMiniController, "_start_ssh_tunnel", lambda self, timeout=10.0: True)
    ctl = _pinned(tunnel=True)
    assert _connect(sdk, ctl, _mini(_rest())) is True
    kwargs = sdk.mod.ReachyMini.call_args.kwargs
    assert (kwargs["host"], kwargs["connection_mode"], kwargs["media_backend"]) == ("127.0.0.1", "network", "default")
    sdk.rest, sdk.rest_reads = [_rest(), _rest(hardware_id=OTHER)], 0
    ctl2 = _pinned(tunnel=True)
    assert _connect(sdk, ctl2, _mini(_rest())) is True
    assert sdk.mod.ReachyMini.call_args.kwargs["media_backend"] == "no_media"


def _proof(monkeypatch, local_id):
    module = MagicMock()
    if isinstance(local_id, BaseException):
        module.get_hardware_id.side_effect = local_id
    else:
        module.get_hardware_id.return_value = local_id
    utils = MagicMock()
    utils.hardware_id = module
    monkeypatch.setitem(sys.modules, "reachy_mini.utils", utils)
    monkeypatch.setitem(sys.modules, "reachy_mini.utils.hardware_id", module)


@pytest.mark.parametrize("local_id", [None, OTHER, PermissionError("iterdir")])
def test_an_unproven_localhost_only_entry_is_a_manual_tunnel(sdk, monkeypatch, local_id):
    """G2: the label proves nothing. Without the onboard proof: network mode to 127.0.0.1, no local DoA; media only
    through a verified wlan_ip (none here: E4)."""
    _proof(monkeypatch, local_id)
    sdk.rest = [_rest(wlan_ip=None)]
    ctl = _pinned(host=None, connection_mode="localhost_only")
    assert _connect(sdk, ctl, _mini(_rest(wlan_ip=None))) is True
    kwargs = sdk.mod.ReachyMini.call_args.kwargs
    assert (kwargs["host"], kwargs["connection_mode"], kwargs["media_backend"]) == ("127.0.0.1", "network", "no_media")
    assert ctl._is_onboard() is False and ctl._link_is_tunnelled() is True


def test_an_unproven_localhost_only_entry_refuses_local_media(sdk, monkeypatch):
    _proof(monkeypatch, None)
    ctl = _pinned(host=None, connection_mode="localhost_only", media_backend="local")
    with pytest.raises(DeviceConfigRefused, match="not provably"):
        _connect(sdk, ctl, _mini(_rest()))
    sdk.mod.ReachyMini.assert_not_called()


def test_a_proven_onboard_entry_keeps_localhost_only_and_its_local_media(sdk, monkeypatch):
    _proof(monkeypatch, PIN)
    ctl = _pinned(host=None, connection_mode="localhost_only", media_backend="local")
    assert _connect(sdk, ctl, _mini(_rest(wlan_ip=None))) is True
    kwargs = sdk.mod.ReachyMini.call_args.kwargs
    assert (kwargs["connection_mode"], kwargs["media_backend"]) == ("localhost_only", "local")
    assert ctl._is_onboard() is True and ctl._link_is_tunnelled() is False


# ─────────────────────────────────────────────────────────────────────────────
# The registry: §4.1
# ─────────────────────────────────────────────────────────────────────────────


class _Plain(RobotController):
    """A controller with no ``expected_identity`` parameter (a 1.x plugin)."""

    created = 0

    def __init__(self, robot_id: str = "plain") -> None:
        super().__init__(robot_id)
        type(self).created += 1

    @property
    def robot_type(self) -> str:
        return "plain"

    def connect(self, timeout: float = 30.0) -> bool:
        self._update_state(connection_state=RobotConnectionState.CONNECTED)
        return True

    def disconnect(self) -> None:
        self._update_state(connection_state=RobotConnectionState.DISCONNECTED)

    def goto_target(self, target):  # pragma: no cover - never moved
        return True

    def look_at_pixel(self, target):  # pragma: no cover - never moved
        return True

    def get_current_pose(self):  # pragma: no cover
        return {}

    def start_recording(self) -> bool:  # pragma: no cover
        return True

    def stop_recording(self) -> bool:  # pragma: no cover
        return True

    def get_video_stream(self):  # pragma: no cover
        return None

    def get_audio_stream(self):  # pragma: no cover
        return None

    def wake_up(self):  # pragma: no cover
        return True

    def goto_sleep(self):  # pragma: no cover
        return True


class _KwargsOnly(_Plain):
    def __init__(self, robot_id: str = "kw", **kwargs) -> None:
        super().__init__(robot_id)


class _SkipsThePin(_Plain):
    """Takes the pin, then a ``connect()`` override that never verifies it (the plugin-subclass red gate)."""

    disconnected = 0

    def __init__(self, robot_id: str = "skips", *, expected_identity: DevicePin = DevicePin.UNPINNED) -> None:
        super().__init__(robot_id)
        self.pin = expected_identity

    def disconnect(self) -> None:
        type(self).disconnected += 1
        super().disconnect()


class _Verifies(_SkipsThePin):
    def connect(self, timeout: float = 30.0) -> bool:
        super().connect(timeout)
        self._verified = self.pin
        return True

    def verified_identity(self) -> DevicePin:
        return getattr(self, "_verified", DevicePin.UNPINNED)


@pytest.fixture
def registry():
    RobotRegistry.reset_instance()
    reg = RobotRegistry()
    for name, cls in (("plain", _Plain), ("kw", _KwargsOnly), ("skips", _SkipsThePin), ("verifies", _Verifies)):
        reg.register_controller_type(name, cls)
    yield reg
    RobotRegistry.reset_instance()


@pytest.mark.parametrize("robot_type", ["plain", "kw"])
def test_a_pinned_entry_is_refused_by_a_controller_that_cannot_take_the_pin(registry, robot_type):
    before = _Plain.created
    with pytest.raises(DeviceIdentityUnverified, match="takes no expected_identity"):
        registry.connect_robot("bot", robot_type, expected_identity=DevicePin(PIN))
    assert _Plain.created == before  # refused before the controller exists
    assert registry.list_robots() == []


def test_a_plugin_connect_that_skips_the_pin_is_refused_and_disconnected(registry):
    before = _SkipsThePin.disconnected
    with pytest.raises(DeviceIdentityUnverified, match="verified unpinned"):
        registry.connect_robot("bot", "skips", expected_identity=DevicePin(PIN))
    assert _SkipsThePin.disconnected == before + 1
    assert registry.list_robots() == []


def test_a_verifying_controller_connects_and_a_same_pin_reuse_is_allowed(registry):
    first = registry.connect_robot("bot", "verifies", expected_identity=DevicePin(PIN))
    assert first is not None
    again = registry.connect_robot_with_status("bot", "verifies", expected_identity=DevicePin(PIN))
    assert again is not None and again.created is False and again.controller is first


def test_a_reuse_of_a_never_verified_controller_is_refused_before_set_primary(registry):
    """S9: an unpinned connect left a live controller; a pinned request must not adopt it."""
    registry.connect_robot("other", "plain")
    registry.connect_robot("bot", "skips")  # takes a pin, connected unpinned: never verified one
    registry.set_primary("other")
    with pytest.raises(DeviceIdentityUnverified, match="already-connected"):
        registry.connect_robot("bot", "skips", set_primary=True, expected_identity=DevicePin(PIN))
    assert registry.primary_id == "other"


def test_a_reuse_verified_for_another_pin_is_refused(registry):
    registry.connect_robot("bot", "verifies", expected_identity=DevicePin(OTHER))
    with pytest.raises(DeviceIdentityUnverified):
        registry.connect_robot("bot", "verifies", expected_identity=DevicePin(PIN))


def test_config_never_carries_the_pin(registry):
    with pytest.raises(RobotsConfigError, match="never from config"):
        registry.connect_robot("bot", "verifies", config={"expected_identity": DevicePin(PIN)})


def test_a_pinned_entry_of_an_unknown_type_raises_instead_of_returning_none(registry):
    """Wire N10: an unpinned unknown type keeps its ``None``; a pinned one never silently gets no robot."""
    assert registry.connect_robot("bot", "nonesuch") is None
    with pytest.raises(RobotsConfigError, match="not a registered controller type"):
        registry.connect_robot("bot", "nonesuch", expected_identity=DevicePin(PIN))


def test_an_unpinned_connect_is_unchanged(registry):
    assert registry.connect_robot("bot", "plain") is not None


def test_the_registry_drives_the_real_controller_end_to_end(registry, sdk):
    registry.register_controller_type("reachy_mini", ReachyMiniController)
    sdk.mod.ReachyMini.return_value = _mini(_rest())
    ctl = registry.connect_robot("bot", "reachy_mini", config={"host": ROBOT_IP}, expected_identity=DevicePin(PIN))
    assert isinstance(ctl, ReachyMiniController) and ctl.verified_identity() == DevicePin(PIN)
    sdk.rest = [_rest(hardware_id=OTHER)]
    sdk.rest_reads = 0
    with pytest.raises(DeviceIdentityMismatch):
        registry.connect_robot("bot2", "reachy_mini", config={"host": ROBOT_IP}, expected_identity=DevicePin(PIN))
    assert registry.list_robots() == ["bot"]


# ─────────────────────────────────────────────────────────────────────────────
# §4.5: a mid-run reconnect
# ─────────────────────────────────────────────────────────────────────────────


class _Reconnecting(_Plain):
    def __init__(self, raises) -> None:
        super().__init__("bot")
        self.raises = raises
        self.connects = 0
        self.stops = 0

    def connect(self, timeout: float = 30.0) -> bool:
        self.connects += 1
        raise self.raises

    def stop_motion(self) -> None:
        self.stops += 1


def test_an_identity_failure_on_reconnect_latches_the_stop_and_is_never_retried():
    ctl = _Reconnecting(DeviceIdentityMismatch("a different robot answers"))
    with pytest.raises(DeviceIdentityMismatch):
        ctl.reconnect(timeout=1.0, max_attempts=3)
    assert (ctl.connects, ctl.stops) == (1, 1)
    assert ctl.state.connection_state == RobotConnectionState.ERROR


def test_an_unreachable_reconnect_keeps_its_retries():
    ctl = _Reconnecting(DeviceUnreachable("Wi-Fi blip"))
    assert ctl.reconnect(timeout=1.0, max_attempts=3) is False
    assert (ctl.connects, ctl.stops) == (3, 0)


def test_the_soft_reconnect_ends_the_run_and_the_teardown_raises_the_refusal():
    from maxim.embodied_runtime.connection import ConnectionMixin
    from maxim.embodied_runtime.media_loop import MediaLoopMixin

    class _Run(ConnectionMixin, MediaLoopMixin):
        pass

    run = _Run.__new__(_Run)
    run.log = logging.getLogger("test_1806_pr1b")
    run._robot = _Reconnecting(DeviceIdentityDivergence("two daemons"))
    run._simulation = False
    run._reconnect_lock = threading.Lock()
    run._live_stop_event = threading.Event()
    degraded: list[bool] = []
    run._degrade_capabilities = lambda: degraded.append(True)
    run.shutdown = lambda: None
    assert run._soft_reconnect(reason="unit test") is False
    assert degraded == [True] and run._live_stop_event.is_set()
    assert run._robot.stops == 1
    with pytest.raises(DeviceIdentityDivergence):
        run._shutdown_after_live(None)
    run._shutdown_after_live(None)  # raised once, then cleared


def test_a_refused_pinned_run_exits_2_with_the_fix_hint(capsys):
    from maxim.cli import _run_stopped_on

    error = DeviceIdentityMismatch("identity mismatch: the daemon at 10.42.0.7:8000 reports fedcba9876543210")
    assert _run_stopped_on(error, logging.getLogger("test_1806_pr1b"), verbosity=0) == 2
    assert isinstance(error, DeviceConnectRefused)


# ─────────────────────────────────────────────────────────────────────────────
# The pieces: probe.refusal / identity_failure, the identity helpers, doctor, the callers
# ─────────────────────────────────────────────────────────────────────────────


def _outcome(**over) -> reachy_probe.ProbeOutcome:
    fields = {
        "target": ROBOT_IP,
        "address": ROBOT_IP,
        "version": "1.8.3",
        "state": "running",
        "hardware_id": PIN,
        "wlan_ip": ROBOT_IP,
        "simulation_enabled": False,
        "mockup_sim_enabled": False,
        "sdk_version": (1, 8),
        "daemon_version": (1, 8),
        "era": "match",
    }
    fields.update(over)
    return reachy_probe.ProbeOutcome(**fields)


def test_refusal_checks_identity_only_for_a_pinned_entry():
    from maxim.hardware.config import RobotConfig

    pinned = RobotConfig("bot", "reachy_mini", hardware_id=DevicePin(PIN))
    assert reachy_probe.refusal(_outcome(hardware_id=OTHER)) is None  # no entry: nothing to compare, as before
    assert reachy_probe.refusal(_outcome(hardware_id=OTHER), RobotConfig("bot", "reachy_mini")) is None
    assert reachy_probe.refusal(_outcome(), pinned) is None
    assert "identity mismatch" in reachy_probe.refusal(_outcome(hardware_id=OTHER), pinned)
    with pytest.raises(ValueError, match="unpinned"):
        reachy_probe.identity_failure(_outcome(), DevicePin.UNPINNED)


@pytest.mark.parametrize(
    "over, error",
    [
        ({"failure": "tcp", "error": "refused"}, DeviceUnreachable),
        ({"state": "starting"}, DeviceUnreachable),
        ({"hardware_id": OTHER}, DeviceIdentityMismatch),
        ({"hardware_id": None}, DeviceIdentityUnreported),
        ({"mockup_sim_enabled": True}, DeviceIdentityMismatch),
        ({"address": "127.0.0.1"}, DeviceConfigRefused),
    ],
)
def test_pinned_refusal_types_each_cause_without_comparing_text(over, error):
    """Review A3: the transport, identity and hygiene halves are classified on their own, never by string equality."""
    refused = reachy_identity.pinned_refusal(_outcome(**over), DevicePin(PIN), local_link=False, robot_id="bot")
    assert type(refused) is error
    assert reachy_identity.pinned_refusal(_outcome(), DevicePin(PIN), local_link=False, robot_id="bot") is None


def test_rest_and_the_session_share_one_status_parse():
    """Review A4: the REST JSON object and the SDK's DaemonStatus model come out as the same ProbeOutcome."""
    rest = _rest()
    model = MagicMock(**{k: v for k, v in rest.items() if k != "state"})
    model.state = MagicMock(value="running")
    model.robot_name = None
    a = reachy_probe.outcome_from_status(rest, target=ROBOT_IP, address=ROBOT_IP)
    b = reachy_probe.outcome_from_status(model, target=ROBOT_IP, address=ROBOT_IP)
    assert a == b


def test_configured_proxies_reads_both_cases_and_the_platform(monkeypatch):
    import os
    import urllib.request

    for name in [n for n in os.environ if n.lower().endswith("_proxy")]:  # review W4: whatever this box sets
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(urllib.request, "getproxies", lambda: {})
    assert maxim_http.configured_proxies() == []
    monkeypatch.setenv("no_proxy", "10.0.0.0/8")
    assert maxim_http.configured_proxies() == []
    monkeypatch.setenv("ws_proxy", "http://proxy:3128")
    monkeypatch.setattr(urllib.request, "getproxies", lambda: {"https": "http://p:1", "no": "x"})
    assert maxim_http.configured_proxies() == ["system:https", "ws_proxy"]

    def broken():
        raise OSError("scutil")

    monkeypatch.setattr(urllib.request, "getproxies", broken)
    assert any("unreadable" in p for p in maxim_http.configured_proxies())


def test_dial_hygiene():
    refusal = reachy_identity.dial_address_refusal
    assert refusal(ROBOT_IP, local_link=False) is None
    assert refusal("100.64.1.2", local_link=False) is None  # CGNAT/Tailscale is allowed
    assert refusal("127.0.0.1", local_link=True) is None
    assert refusal("10.0.0.1", local_link=True) is not None
    assert refusal(None, local_link=False) is not None
    assert refusal("255.255.255.255", local_link=False) is not None


def test_session_outcome_reads_the_sdk_status_model():
    status = MagicMock()
    status.hardware_id = PIN
    status.state = MagicMock(value="running")
    status.version = "1.8.3"
    status.wlan_ip = ROBOT_IP
    status.simulation_enabled = False
    status.mockup_sim_enabled = False
    status.media_released = False
    status.robot_name = "reachy_mini"
    mini = MagicMock()
    mini.client.get_status.return_value = status
    out = reachy_identity.session_outcome(mini, address=ROBOT_IP, timeout_s=1.0)
    assert (out.hardware_id, out.state, out.simulation_enabled) == (PIN, "running", False)
    mini.client.get_status.assert_called_once_with(wait=True, timeout=1.0)


def test_doctor_fails_a_pinned_entry_whose_daemon_is_another_robot(monkeypatch):
    from maxim.doctor import checks
    from maxim.hardware.config import RobotConfig

    monkeypatch.setattr(maxim_http, "sdk_client_proxies", lambda ws_url, http_url: maxim_http.ClientProxies())
    monkeypatch.setattr(maxim_http, "configured_proxies", lambda: [])  # the media note reads it (DAW1)
    bot = RobotConfig("bot", "reachy_mini", config={"host": ROBOT_IP}, hardware_id=DevicePin(PIN))
    row = checks._pinned_robot_row("robot:bot", bot, _outcome(hardware_id=OTHER))
    assert row is not None and row.status == "fail" and row.fix == DeviceIdentityError.fix_hint
    assert checks._pinned_robot_row("robot:bot", bot, _outcome()) is None
    monkeypatch.setattr(
        maxim_http,
        "sdk_client_proxies",
        lambda ws_url, http_url: maxim_http.ClientProxies(proxied=("requests -> http://p:3128",)),
    )
    proxied = checks._pinned_robot_row("robot:bot", bot, _outcome())
    assert proxied.status == "fail" and f"NO_PROXY={ROBOT_IP}" in proxied.message


def test_the_bulk_connect_passes_each_entrys_pin():
    from maxim.hardware.config import RobotsConfig, connect_configured_robots

    seen: dict[str, DevicePin] = {}

    class _Registry:
        def connect_robot(self, *, robot_id, expected_identity, **_kw):
            seen[robot_id] = expected_identity
            if expected_identity.is_pinned:
                raise DeviceIdentityMismatch("another robot")
            return object()

    cfg = RobotsConfig.from_dict({"robots": {"pinned": {"hardware_id": PIN}, "free": {}}})
    assert connect_configured_robots(_Registry(), cfg) == {"pinned": False, "free": True}  # type: ignore[arg-type]
    assert seen == {"pinned": DevicePin(PIN), "free": DevicePin.UNPINNED}


def test_the_robot_runtime_passes_the_resolved_entrys_pin(monkeypatch):
    from maxim.embodied_runtime import selfy
    from maxim.runtime.capabilities import RuntimeCapabilities
    from maxim.hardware.config import RobotConfig

    entry = RobotConfig("bot", "reachy_mini", hardware_id=DevicePin(PIN))
    seen: dict = {}

    def resolve(self, media_backend):
        self._resolved_robot_config = entry
        return "bot", "reachy_mini", {}

    class _Registry:
        def connect_robot(self, **kw):
            seen.update(kw)
            return None

    monkeypatch.setattr(selfy.Maxim, "_resolve_robot_connection", resolve)
    monkeypatch.setattr(selfy, "_robot_registry", _Registry())
    run = selfy.Maxim.__new__(selfy.Maxim)
    run.log = logging.getLogger("test_1806_pr1b")
    run._capabilities = RuntimeCapabilities()
    run._connect_robot("default", 5.0)
    assert seen["expected_identity"] == DevicePin(PIN)


# ─── construction ───


def test_a_directly_built_controller_holds_the_camera_rule():
    with pytest.raises(InvalidConfigError, match="reads THIS machine's camera"):
        ReachyMiniController(host=ROBOT_IP, media_backend="gstreamer")
    with pytest.raises(InvalidConfigError, match="tunnel"):
        ReachyMiniController(host=ROBOT_IP, tunnel=True, connection_mode="localhost_only", media_backend="local")
    assert ReachyMiniController(connection_mode="Localhost_Only", media_backend="Local")._media_backend == "local"


def test_expected_identity_must_be_a_pin():
    with pytest.raises(TypeError, match="DevicePin"):
        ReachyMiniController(expected_identity=PIN)  # type: ignore[arg-type]


def test_a_tunnel_whose_ssh_process_exited_never_takes_a_foreign_listener(monkeypatch):
    """Safety N10: something else listening on :8000 is not the tunnel."""
    ctl = ReachyMiniController(host=ROBOT_IP, tunnel=True)
    proc = MagicMock(spec=subprocess.Popen)
    proc.poll.return_value = 255
    proc.returncode = 255
    ctl._tunnel_proc = proc
    monkeypatch.setattr(reachy_probe, "tcp_connect_error", lambda *_a, **_k: None)
    assert ctl._wait_local_port(8000, timeout=0.5) is False


# ─────────────────────────────────────────────────────────────────────────────
# Review round 1 folds (Executor E*, Architecture A*, Wire W*)
# ─────────────────────────────────────────────────────────────────────────────


class _ConnectsFalse(_SkipsThePin):
    def connect(self, timeout: float = 30.0) -> bool:
        return False


class _RaisingDisconnect(_SkipsThePin):
    def disconnect(self) -> None:
        raise RuntimeError("plugin disconnect blew up")


def test_a_pinned_entry_never_comes_back_none(registry):
    """A1/W1/E1: both remaining None exits raise for a pinned entry, so selfy never runs it headless."""
    registry.register_controller_type("false", _ConnectsFalse)
    with pytest.raises(DeviceUnreachable, match="returned False"):
        registry.connect_robot("bot", "false", expected_identity=DevicePin(PIN))
    assert registry.connect_robot("bot", "false") is None  # unpinned keeps its None
    registry.connect_robot("taken", "plain")
    with pytest.raises(DeviceIdentityUnverified, match="already connected as type"):
        registry.connect_robot("taken", "verifies", expected_identity=DevicePin(PIN))
    assert registry.connect_robot("taken", "verifies") is None


def test_a_raising_disconnect_never_replaces_the_refusal(registry):
    """E2: the CLI's exit 2 rests on the refusal's type."""
    registry.register_controller_type("raising", _RaisingDisconnect)
    with pytest.raises(DeviceIdentityUnverified):
        registry.connect_robot("bot", "raising", expected_identity=DevicePin(PIN))


def test_an_uninspectable_constructor_or_a_raising_accessor_is_refused(registry, monkeypatch):
    import inspect

    from maxim.hardware import registry as registry_mod

    real = inspect.signature

    def sig(obj, *a, **k):
        if getattr(obj, "__qualname__", "") == "_SkipsThePin.__init__":
            raise ValueError("no signature")
        return real(obj, *a, **k)

    monkeypatch.setattr(inspect, "signature", sig)
    with pytest.raises(DeviceIdentityUnverified, match="cannot be inspected"):
        registry.connect_robot("bot", "verifies", expected_identity=DevicePin(PIN))
    monkeypatch.setattr(inspect, "signature", real)

    class _Raises:
        def verified_identity(self):
            raise RuntimeError("accessor broke")

    with pytest.raises(DeviceIdentityUnverified, match="raised RuntimeError"):
        registry_mod._require_verified(_Raises(), DevicePin(PIN), "bot", reused=False)
    with pytest.raises(TypeError, match="DevicePin"):
        registry.connect_robot("bot", "verifies", expected_identity=PIN)  # type: ignore[arg-type]


def test_a_missing_sdk_is_a_config_refusal_carrying_the_install_hint(sdk, monkeypatch):
    """A2/D2E4: never "robot unreachable"; typed (exit 2) and chained, with the optional-deps message intact."""
    from maxim.utils import optional_deps

    def missing(name, **_k):
        raise optional_deps.OptionalDependencyError(import_name=name, extra="reachy")

    monkeypatch.setattr(optional_deps, "require_optional_dependency", missing)
    with pytest.raises(DeviceLocalRefused) as info:  # no robot could pass it (#1806 PR 3, DA2-1)
        _connect(sdk, _pinned(), _mini(_rest()))
    assert isinstance(info.value.__cause__, optional_deps.OptionalDependencyError)
    assert "reachy" in str(info.value)


@pytest.mark.parametrize(
    "build, needle",
    [
        (lambda: _pinned(host=None, tunnel=True), "tunnel: true needs host"),
        (lambda: _pinned(), "pre-v1.5.0"),
    ],
)
def test_local_setting_refusals_are_config_refusals(sdk, monkeypatch, build, needle):
    """A2/E10: a local cause gets the config fix hint, and the reconnect never retries it."""
    monkeypatch.setattr(reachy_probe, "installed_sdk_version", lambda: (1, 4) if needle == "pre-v1.5.0" else (1, 8))
    with pytest.raises(DeviceConfigRefused, match=needle) as info:
        _connect(sdk, build(), _mini(_rest()))
    # the SDK's era refuses every robot (DeviceLocalRefused, #1806 PR 3 DA2-1); a tunnel without host is this entry's
    assert isinstance(info.value, DeviceLocalRefused) is (needle == "pre-v1.5.0")


def test_a_failed_ssh_tunnel_on_a_pinned_entry_is_unreachable(sdk, monkeypatch):
    monkeypatch.setattr(ReachyMiniController, "_start_ssh_tunnel", lambda self, timeout=10.0: False)
    with pytest.raises(DeviceUnreachable, match="SSH tunnel"):
        _connect(sdk, _pinned(tunnel=True), _mini(_rest()))


def test_a_config_refusal_on_reconnect_stops_and_is_never_retried():
    ctl = _Reconnecting(DeviceConfigRefused("a proxy is configured"))
    with pytest.raises(DeviceConfigRefused):
        ctl.reconnect(timeout=1.0, max_attempts=3)
    assert (ctl.connects, ctl.stops) == (1, 1)


def test_any_session_read_failure_is_classified_by_the_re_probe(sdk):
    """E4: not only a timeout. Our own daemon on the re-probe: unreachable, with this connect's own cleanup."""
    ctl = _pinned(media_backend="no_media")
    mini = _mini(RuntimeError("socket closed"), released=True)
    with pytest.raises(DeviceUnreachable, match="no status could be read"):
        _connect(sdk, ctl, mini)
    assert mini.acquire_media.call_count == 1
    sdk.rest = [_rest(), _rest(hardware_id=OTHER)]
    sdk.rest_reads = 0
    other = _mini(RuntimeError("socket closed"), released=True)
    with pytest.raises(DeviceIdentityDivergence):
        _connect(sdk, _pinned(media_backend="no_media"), other)
    other.acquire_media.assert_not_called()


def test_the_re_probe_of_a_pinned_tunnel_accepts_its_own_loopback(sdk, monkeypatch):
    """The re-probe uses the connect's own link: a tunnel's 127.0.0.1 is not a hygiene failure there."""
    monkeypatch.setattr(ReachyMiniController, "_start_ssh_tunnel", lambda self, timeout=10.0: True)
    with pytest.raises(DeviceUnreachable, match="no status could be read"):
        _connect(sdk, _pinned(tunnel=True), _mini(TimeoutError("Status not received in time.")))


def test_a_media_close_that_raises_does_not_stop_the_divergence_cleanup(sdk):
    ctl = _pinned()
    mini = _mini(_rest(hardware_id=OTHER))
    mini.media.close.side_effect = RuntimeError("gstreamer")
    with pytest.raises(DeviceIdentityDivergence):
        _connect(sdk, ctl, mini)
    assert ctl._mini is None


@pytest.mark.parametrize("onboard", [True, False])
def test_the_doa_reader_and_the_readback_deadline_follow_the_proof(sdk, monkeypatch, onboard):
    """N5 / E11: both call sites key on the proof outcome for a pinned entry, not on the localhost_only label."""
    from maxim.embodiment import audio_localization
    from maxim.hardware.reachy import controller as controller_mod

    _proof(monkeypatch, PIN if onboard else None)
    ctl = _pinned(host=None, connection_mode="localhost_only", media_backend="no_media")
    assert _connect(sdk, ctl, _mini(_rest(wlan_ip=None))) is True
    monkeypatch.setattr(audio_localization, "make_reachy_doa_reader", lambda mini: "usb")
    monkeypatch.setattr(audio_localization, "make_reachy_rest_doa_reader", lambda host: "rest")
    assert ctl.get_doa_reader() == ("usb" if onboard else "rest")
    seen: dict = {}

    def fetch(url, **kw):
        seen["timeout"] = kw["timeout"]
        raise TimeoutError("unit test")

    from maxim.utils import http as maxim_http

    monkeypatch.setattr(maxim_http, "fetch_url", fetch)
    with pytest.raises(Exception):
        ctl._get_state_full()
    expected = controller_mod.FRESH_READ_DEADLINE_S if onboard else controller_mod.FRESH_READ_DEADLINE_TUNNEL_S
    assert seen["timeout"].read_s == expected


def _run_mixin():
    from maxim.embodied_runtime.connection import ConnectionMixin
    from maxim.embodied_runtime.media_loop import MediaLoopMixin

    class _Run(ConnectionMixin, MediaLoopMixin):
        pass

    run = _Run.__new__(_Run)
    run.log = logging.getLogger("test_1806_pr1b")
    run._simulation = False
    run._reconnect_lock = threading.Lock()
    run._live_stop_event = threading.Event()
    run._degrade_capabilities = lambda: None
    run.shutdown = lambda: None
    return run


def test_a_refused_run_never_reconnects_again_even_without_a_stop_event():
    """E7: the gate is the stored refusal, not only the live loop's event."""
    run = _run_mixin()
    run._live_stop_event = None
    run._robot = _Reconnecting(DeviceIdentityMismatch("another robot"))
    assert run._soft_reconnect(reason="first") is False
    run._last_reconnect_ts = 0.0
    assert run._soft_reconnect(reason="second") is False
    assert run._robot.connects == 1


def test_a_refusal_is_logged_when_another_exception_is_leaving_live(caplog):
    """W6: the other exception wins the exit code, but the refusal is never dropped unseen."""
    run = _run_mixin()
    run._run_refusal = DeviceIdentityMismatch("another robot")
    with caplog.at_level(logging.ERROR, logger="test_1806_pr1b"):
        try:
            raise KeyError("the loop broke")
        except KeyError:
            run._shutdown_after_live(None)
    assert any("refused reconnect" in r.getMessage() for r in caplog.records)
    assert run._run_refusal is None


def test_a_reconnect_that_leaves_the_pin_unverified_ends_the_run():
    """W5: a plugin that verifies only on its first connect is not trusted after a reconnect."""
    from maxim.hardware.config import RobotConfig

    class _Unverified(_Plain):
        stops = 0

        def stop_motion(self) -> None:
            type(self).stops += 1

    run = _run_mixin()
    run._robot = _Unverified("bot")
    run._resolved_robot_config = RobotConfig("bot", "verifies", hardware_id=DevicePin(PIN))
    run._resume_after_reconnect = lambda robot: True
    assert run._soft_reconnect(reason="unit test") is False
    assert isinstance(run._run_refusal, DeviceIdentityUnverified) and run._live_stop_event.is_set()
    assert _Unverified.stops == 1


def test_an_unpinned_tunnel_runs_without_media(sdk, monkeypatch, caplog):
    """W3: the SSH tunnel carries :8000 only; WebRTC would go to wlan_ip:8443 or this host's :8443."""
    monkeypatch.setattr(ReachyMiniController, "_start_ssh_tunnel", lambda self, timeout=10.0: True)
    ctl = ReachyMiniController(host=ROBOT_IP, tunnel=True)
    sdk.mod.ReachyMini.return_value = _mini(_rest())
    with caplog.at_level(logging.WARNING, logger="maxim.hardware.reachy.controller"):
        assert ctl.connect(timeout=2.0) is True
    assert sdk.mod.ReachyMini.call_args.kwargs["media_backend"] == "no_media"
    assert any("forced to no_media" in r.getMessage() for r in caplog.records)


def test_a_tunnel_refuses_when_its_local_port_is_already_taken(monkeypatch):
    """E6: ssh binds -L only after it authenticates, so a listener already there would pass the port wait."""
    ctl = ReachyMiniController(host=ROBOT_IP, tunnel=True)
    popen = MagicMock()
    monkeypatch.setattr(subprocess, "Popen", popen)
    monkeypatch.setattr(reachy_probe, "tcp_connect_error", lambda *_a, **_k: None)
    assert ctl._start_ssh_tunnel(timeout=0.5) is False
    popen.assert_not_called()


def _doctor_row(monkeypatch, robot, outcome):
    from maxim import _offline
    from maxim.doctor import checks

    monkeypatch.setattr(_offline, "is_offline", lambda: False)
    monkeypatch.setattr(reachy_probe, "probe_daemon", lambda *a, **k: outcome)
    return checks._check_one_robot(None, robot)  # type: ignore[arg-type]


def test_doctor_never_says_connects_as_given_or_ok_for_a_pinned_entry_the_run_refuses(monkeypatch):
    """W2/E9: a pinned IPv6 host, and a name that resolves to a non-robot address, are fail rows."""
    from maxim.hardware.config import RobotConfig

    monkeypatch.setattr(maxim_http, "configured_proxies", lambda: [])
    pinned = RobotConfig("bot", "reachy_mini", config={"host": "fd00::5"}, hardware_id=DevicePin(PIN))
    ipv6 = reachy_probe.ProbeOutcome(target="fd00::5", failure="unsupported", error="IPv6 host: not probed")
    assert _doctor_row(monkeypatch, pinned, ipv6).status == "fail"
    unpinned = RobotConfig("bot", "reachy_mini", config={"host": "fd00::5"})
    assert _doctor_row(monkeypatch, unpinned, ipv6).status == "info"
    named = RobotConfig("bot", "reachy_mini", config={"host": "reachy.local"}, hardware_id=DevicePin(PIN))
    row = _doctor_row(monkeypatch, named, _outcome(address="169.254.1.2", wlan_ip="169.254.1.2"))
    assert row.status == "fail" and row.fix == DeviceConfigRefused.fix_hint


def test_doctor_fails_a_pinned_non_reachy_type_the_run_would_refuse(registry):
    """DE3: the registry's own type check, so doctor never calls a pinned entry connectable that the run refuses."""
    from maxim.doctor import checks
    from maxim.hardware.config import RobotConfig

    def row(robot_type):
        return checks._check_one_robot(None, RobotConfig("bot", robot_type, hardware_id=DevicePin(PIN)))  # type: ignore[arg-type]

    assert row("plain").status == "fail" and "takes no expected_identity" in row("plain").message
    assert row("nonesuch").status == "fail"
    assert row("verifies").status == "info" and "verifies it at connect" in row("verifies").message
    assert checks._check_one_robot(None, RobotConfig("bot", "plain")).status == "info"  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "over, fix_needle",
    [
        ({"era": "minor_drift", "daemon_version": (1, 7), "version": "1.7.0"}, "pip install"),
        ({"era": "sdk_missing", "sdk_version": None}, "pip install"),
        ({"state": "starting"}, "journalctl"),
    ],
)
def test_doctor_keeps_its_specific_fix_for_a_pinned_entry_and_fails_it(monkeypatch, over, fix_needle):
    """DE2/DW2: era and state rows keep doctor's own fix; a pinned run refuses them, so they fail."""
    from maxim.hardware.config import RobotConfig

    monkeypatch.setattr(maxim_http, "configured_proxies", lambda: [])
    pinned = RobotConfig("bot", "reachy_mini", config={"host": ROBOT_IP}, hardware_id=DevicePin(PIN))
    row = _doctor_row(monkeypatch, pinned, _outcome(**over))
    assert row.status == "fail" and fix_needle in row.fix
    unpinned = RobotConfig("bot", "reachy_mini", config={"host": ROBOT_IP})
    assert _doctor_row(monkeypatch, unpinned, _outcome(**over)).status == "warn"


def test_a_pinned_era_drift_is_a_config_refusal():
    refused = reachy_identity.pinned_refusal(
        _outcome(era="minor_drift", version="1.7.0"), DevicePin(PIN), local_link=False, robot_id="bot"
    )
    assert type(refused) is DeviceConfigRefused and "reachy_mini==1.7.0" in str(refused)


# ─── delta round 1 folds ───


def test_a_transient_unreachable_reconnect_never_ends_a_pinned_run():
    """DE1: a Wi-Fi blip is retried later; only a reconnect that SUCCEEDED is checked for the pin."""
    from maxim.hardware.config import RobotConfig

    run = _run_mixin()
    run._robot = _Reconnecting(DeviceUnreachable("Wi-Fi blip"))
    run._resolved_robot_config = RobotConfig("bot", "verifies", hardware_id=DevicePin(PIN))
    assert run._soft_reconnect(reason="unit test") is False
    assert run._run_refusal is None and not run._live_stop_event.is_set()
    assert run._robot.stops == 0


def test_a_raising_verified_identity_after_a_reconnect_ends_the_run_instead_of_escaping():
    from maxim.hardware.config import RobotConfig

    class _Broken(_Plain):
        def verified_identity(self):
            raise RuntimeError("accessor broke")

        def stop_motion(self) -> None:
            pass

    run = _run_mixin()
    run._robot = _Broken("bot")
    run._resolved_robot_config = RobotConfig("bot", "verifies", hardware_id=DevicePin(PIN))
    run._resume_after_reconnect = lambda robot: True
    assert run._soft_reconnect(reason="unit test") is False
    assert isinstance(run._run_refusal, DeviceIdentityUnverified)


def test_only_the_pinned_connects_missing_sdk_changes_the_exit_code():
    """D2E4: a bare OptionalDependencyError in the run loop keeps its exit 1; the pinned connect's typed one exits 2."""
    from maxim.cli import _run_stopped_on
    from maxim.utils.optional_deps import OptionalDependencyError

    log = logging.getLogger("test_1806_pr1b")
    assert _run_stopped_on(OptionalDependencyError(import_name="cv2", extra="vision"), log, verbosity=0) == 1
    assert _run_stopped_on(DeviceConfigRefused("reachy_mini is not installed"), log, verbosity=0) == 2


def test_the_tunnel_owns_its_listener():
    """D2E1: no ssh multiplexing, so a ControlPersist master never keeps :8000 open after this tunnel stops."""
    ctl = ReachyMiniController(host=ROBOT_IP, tunnel=True)
    captured: dict = {}

    def popen(cmd, **_kw):
        captured["cmd"] = cmd
        return MagicMock()

    with (
        patch("subprocess.Popen", side_effect=popen),
        patch.object(ReachyMiniController, "_wait_local_port", return_value=True),
        patch.object(ReachyMiniController, "_tunnel_port_taken", staticmethod(lambda: False)),
    ):
        assert ctl._start_ssh_tunnel(timeout=0.5) is True
    joined = " ".join(captured["cmd"])
    assert "ControlMaster=no" in joined and "ControlPath=none" in joined


def test_a_killed_tunnel_is_reaped_so_its_listener_closes():
    ctl = ReachyMiniController(host=ROBOT_IP, tunnel=True)
    proc = MagicMock()
    proc.wait.side_effect = [subprocess.TimeoutExpired("ssh", 3.0), 0]
    ctl._tunnel_proc = proc
    ctl._stop_ssh_tunnel()
    proc.kill.assert_called_once()
    assert proc.wait.call_count == 2 and ctl._tunnel_proc is None


def test_an_unreadable_daemon_version_is_unreachable_without_a_pip_hint():
    refused = reachy_identity.pinned_refusal(
        _outcome(era="unknown", version="dev-build", daemon_version=None),
        DevicePin(PIN),
        local_link=False,
        robot_id="b",
    )
    assert type(refused) is DeviceUnreachable and "pip install" not in str(refused)


def test_a_taken_tunnel_port_is_a_config_refusal_for_a_pinned_entry(sdk, monkeypatch):
    """DE5: a persistent local listener is a setting, never retried as an unreachable robot."""
    monkeypatch.setattr(ReachyMiniController, "_tunnel_port_taken", staticmethod(lambda: True))
    with pytest.raises(DeviceConfigRefused, match="already in use"):
        _connect(sdk, _pinned(tunnel=True), _mini(_rest()))


def test_a_missing_sdk_on_reconnect_is_a_typed_refusal_that_stops():
    """DW7: never an OptionalDependencyError escaping into a capture thread."""
    from maxim.utils.optional_deps import OptionalDependencyError

    ctl = _Reconnecting(OptionalDependencyError(import_name="reachy_mini", extra="reachy"))
    with pytest.raises(DeviceLocalRefused) as info:
        ctl.reconnect(timeout=1.0, max_attempts=3)
    assert isinstance(info.value.__cause__, OptionalDependencyError)
    assert (ctl.connects, ctl.stops) == (1, 1)


# ─── delta round 2 folds ───


def test_doctor_in_a_fresh_process_gives_a_pinned_simulated_entry_the_runs_own_refusal():
    """D2A1/D2E3/D2W1: no registration site imported, exactly as in a real `maxim doctor` process."""
    from maxim.doctor import checks
    from maxim.hardware.config import RobotConfig

    RobotRegistry.reset_instance()
    try:
        row = checks._check_one_robot(None, RobotConfig("bot", "simulated", hardware_id=DevicePin(PIN)))  # type: ignore[arg-type]
    finally:
        RobotRegistry.reset_instance()
    assert row.status == "fail" and "takes no expected_identity" in row.message
    assert row.fix == DeviceIdentityUnverified.fix_hint


def test_register_builtin_types_replaces_a_type_already_registered():
    """D18 (owner 2026-11-30; landed in 1d-i): built-ins always win; this re-points the pre-D18 'keeps' pin."""
    RobotRegistry.reset_instance()
    try:
        reg = RobotRegistry()
        reg._controller_types["simulated"] = _Plain  # a pre-D18 caller's leftover (the public path now refuses)
        reg.register_builtin_types()
        assert reg._controller_types["simulated"] is SimulatedController
        assert reg._controller_types["reachy_mini"] is ReachyMiniController
    finally:
        RobotRegistry.reset_instance()


def test_doctor_checks_the_proxy_after_the_probe_like_the_run(monkeypatch):
    """1b-ii: the proxy rule needs the probed address, so a transport failure is reported first, as the run does."""
    from maxim.hardware.config import RobotConfig

    monkeypatch.setattr(
        maxim_http,
        "sdk_client_proxies",
        lambda ws_url, http_url: maxim_http.ClientProxies(proxied=("requests -> http://p:3128",)),
    )
    pinned = RobotConfig("bot", "reachy_mini", config={"host": ROBOT_IP}, hardware_id=DevicePin(PIN))
    assert "journalctl" in _doctor_row(monkeypatch, pinned, _outcome(state="starting")).fix
    assert "NO_PROXY" in _doctor_row(monkeypatch, pinned, _outcome()).message


# ─────────────────────────────────────────────────────────────────────────────
# PR 1b-ii: the relaxations (E2's re-acquire, D16, the per-library proxy resolvers)
# ─────────────────────────────────────────────────────────────────────────────


class _Acquire:
    """``maxim_http.fetch_url`` for ``POST /api/media/acquire``; every other URL is unexpected."""

    def __init__(self, status: int | BaseException = 200) -> None:
        self.status = status
        self.calls: list[tuple[str, dict]] = []

    def __call__(self, url, **kw):
        assert url.endswith("/api/media/acquire"), url
        self.calls.append((url, kw))
        if isinstance(self.status, BaseException):
            raise self.status
        if not 200 <= self.status < 300:  # the real fetch_url raises on a non-2xx (review E5)
            error = maxim_http.HTTPServerError if self.status >= 500 else maxim_http.HTTPClientError
            raise error("_external", status=self.status, message=f"HTTP {self.status}")
        return MagicMock(status=self.status)


def test_e2_a_carried_release_is_reacquired_over_rest_before_a_media_connect(sdk, monkeypatch):
    acquire = _Acquire(200)
    monkeypatch.setattr(maxim_http, "fetch_url", acquire)
    sdk.rest = [_rest(media_released=True)]
    ctl = _pinned()
    ctl._media_released_by_connect = True  # carried from an earlier connect whose re-acquire never landed
    assert _connect(sdk, ctl, _mini(_rest())) is True
    url, kw = acquire.calls[0]
    assert url == f"http://{ROBOT_IP}:8000/api/media/acquire"
    assert kw["method"] == "POST" and kw["strict"] is True and kw["address_policy"] == "private"
    assert ctl._media_released_by_connect is False
    assert sdk.mod.ReachyMini.call_args.kwargs["media_backend"] == "default"


def test_e2_a_failed_reacquire_keeps_the_ownership_and_takes_no_media(sdk, monkeypatch):
    monkeypatch.setattr(maxim_http, "fetch_url", _Acquire(503))
    ctl = _pinned()
    ctl._media_released_by_connect = True
    assert _connect(sdk, ctl, _mini(_rest())) is True
    assert sdk.mod.ReachyMini.call_args.kwargs["media_backend"] == "no_media"


def test_e2_never_runs_for_a_no_media_connect_or_before_step_1(sdk, monkeypatch):
    acquire = _Acquire(200)
    monkeypatch.setattr(maxim_http, "fetch_url", acquire)
    ctl = _pinned(media_backend="no_media")
    ctl._media_released_by_connect = True
    assert _connect(sdk, ctl, _mini(_rest())) is True
    sdk.rest, sdk.rest_reads = [_rest(hardware_id=OTHER)], 0
    ctl2 = _pinned()
    ctl2._media_released_by_connect = True
    with pytest.raises(DeviceIdentityMismatch):
        _connect(sdk, ctl2, _mini(_rest()))
    assert acquire.calls == []


def test_e2_red_gate_reacquire_then_divergence_then_a_third_party_release_never_acquires(sdk, monkeypatch):
    """§4.3 E1/E2: the snapshot is taken AFTER the re-acquire, so a divergence restores "not ours", and a later
    third-party release is never re-acquired by this controller."""
    monkeypatch.setattr(maxim_http, "fetch_url", _Acquire(200))
    sdk.rest = [_rest(media_released=True)]
    ctl = _pinned()
    ctl._media_released_by_connect = True
    diverged = _mini(_rest(hardware_id=OTHER))
    with pytest.raises(DeviceIdentityDivergence):
        _connect(sdk, ctl, diverged)
    assert ctl._media_released_by_connect is False
    sdk.rest, sdk.rest_reads = [_rest(media_released=True)], 0  # someone else released it meanwhile
    after = _mini(_rest(), released=True)
    assert _connect(sdk, ctl, after) is True
    ctl.disconnect()
    after.acquire_media.assert_not_called()
    diverged.acquire_media.assert_not_called()


def _sighted(status) -> MagicMock:
    """A fake SDK handle whose media manager HAS a camera (``_mini`` builds a blind one)."""
    mini = _mini(status)
    mini.media.camera = MagicMock()
    return mini


def test_d16_a_reconnect_that_would_lose_the_camera_ends_the_run_without_releasing_it(sdk):
    ctl = _pinned()
    assert _connect(sdk, ctl, _sighted(_rest())) is True  # with the camera
    sdk.rest, sdk.rest_reads = [_rest(wlan_ip=None)], 0  # the media target can no longer be shown
    sdk.mod.ReachyMini.reset_mock()
    with pytest.raises(DeviceMediaUnavailable, match="lose its media, the camera or microphone"):
        ctl.reconnect(timeout=1.0, max_attempts=3)
    sdk.mod.ReachyMini.assert_not_called()  # raised before ReachyMini(, so nothing was released
    assert ctl._stop_latched is True  # the reconnect's stop latch (§4.5)


def test_d16_a_first_connect_without_a_verified_camera_still_connects(sdk):
    sdk.rest = [_rest(wlan_ip=None)]
    assert _connect(sdk, _pinned(), _mini(_rest(wlan_ip=None))) is True
    assert sdk.mod.ReachyMini.call_args.kwargs["media_backend"] == "no_media"


def test_d16_a_run_that_never_had_the_camera_reconnects_without_it(sdk):
    ctl = _pinned(media_backend="no_media")
    assert _connect(sdk, ctl, _mini(_rest())) is True
    sdk.rest, sdk.rest_reads = [_rest(wlan_ip=None)], 0
    assert ctl.reconnect(timeout=1.0, max_attempts=1) is True


# ── D19 (#1806 PR 1c): a reconnect that CONNECTS but comes back without a stream the run had ends the run ──


def test_d19_a_reconnect_that_comes_back_without_the_camera_ends_the_run(sdk):
    ctl = _pinned()
    assert _connect(sdk, ctl, _sighted(_rest())) is True
    assert ctl._connected_streams == (True, False)
    sdk.rest, sdk.rest_reads = [_rest()], 0  # wlan_ip still verifies, so D16's pre-connect check passes
    sdk.mod.ReachyMini.reset_mock()
    sdk.mod.ReachyMini.return_value = _mini(_rest())  # ... but the SDK comes back with no camera
    with pytest.raises(DeviceMediaUnavailable, match="came back without its camera.*D19"):
        ctl.reconnect(timeout=1.0, max_attempts=3)
    assert sdk.mod.ReachyMini.call_count == 1  # never retried
    assert ctl._stop_latched is True  # latched before anything could move (the latch never cleared)
    assert ctl.state.connection_state is not RobotConnectionState.CONNECTED
    assert ctl._streams_required_on_reconnect == (False, False)  # reset after the reconnect


def test_d19_a_mic_only_run_is_stopped_on_losing_the_microphone_and_says_so(sdk):
    ctl = _pinned()
    heard = _mini(_rest())
    heard.media.audio = MagicMock()
    assert _connect(sdk, ctl, heard) is True
    sdk.rest, sdk.rest_reads = [_rest()], 0
    sdk.mod.ReachyMini.return_value = _mini(_rest())
    with pytest.raises(DeviceMediaUnavailable, match="without its microphone") as caught:
        ctl.reconnect(timeout=1.0, max_attempts=1)
    assert "camera" not in str(caught.value).split("(media_backend")[0]  # DAW8: a mic-only run is not told "camera"


def test_d19_a_reconnect_that_keeps_its_streams_reconnects(sdk):
    ctl = _pinned()
    assert _connect(sdk, ctl, _sighted(_rest())) is True
    sdk.rest, sdk.rest_reads = [_rest()], 0
    sdk.mod.ReachyMini.return_value = _sighted(_rest())
    assert ctl.reconnect(timeout=1.0, max_attempts=1) is True
    assert ctl._stop_latched is False


def test_d19_a_deliberate_connect_after_disconnect_is_not_held_to_the_old_streams(sdk):
    ctl = _pinned()
    assert _connect(sdk, ctl, _sighted(_rest())) is True
    ctl.disconnect()
    sdk.rest, sdk.rest_reads = [_rest()], 0
    assert _connect(sdk, ctl, _mini(_rest())) is True  # a new connection, now blind: allowed


# ── The address of a pinned entry (#1806 PR 1c, §4.2): host:, else hostname:, never a derived .local ──


def test_a_pinned_entry_is_looked_for_at_its_hostname(sdk, monkeypatch):
    probed = []
    real = reachy_probe.probe_daemon

    def spy(target, **kw):
        probed.append((target, kw.get("explicit_host")))
        return real(target, **kw)

    monkeypatch.setattr(reachy_probe, "probe_daemon", spy)
    monkeypatch.setattr(reachy_probe, "resolve_ipv4", lambda name, timeout: ROBOT_IP)
    ctl = _pinned(host=None, hostname="rosie.lan", robot_name="alice")
    assert _connect(sdk, ctl, _mini(_rest())) is True
    assert probed[0] == ("rosie.lan", False)  # re-resolved, so no IPv6 second lookup (review E2)
    assert sdk.mod.ReachyMini.call_args.kwargs["host"] == ROBOT_IP  # the verified literal, never the name


def test_a_pinned_entry_with_no_address_is_refused_before_any_probe(sdk, monkeypatch):
    monkeypatch.setattr(reachy_probe, "probe_daemon", MagicMock(side_effect=AssertionError("probed")))
    ctl = _pinned(host=None, robot_name="alice")
    with pytest.raises(DeviceConfigRefused, match="has no address"):
        _connect(sdk, ctl, _mini(_rest()))
    sdk.mod.ReachyMini.assert_not_called()


def test_the_unpinned_precheck_uses_hostname_before_the_daemon_name(monkeypatch):
    seen = []
    monkeypatch.setattr(
        reachy_probe,
        "probe_daemon",
        lambda target, **kw: seen.append((target, kw["explicit_host"]))
        or reachy_probe.ProbeOutcome(target=target, port=8000, failure="resolve", error="unit"),
    )
    assert ReachyMiniController(hostname="rosie.lan")._precheck_daemon("network", 1.0) == (None, None)
    assert ReachyMiniController(robot_name="reachy_mini")._precheck_daemon("network", 1.0) == (None, None)
    assert ReachyMiniController(host="10.9.9.9", hostname="x")._precheck_daemon("network", 1.0) == (None, None)
    assert seen == [("rosie.lan", False), ("reachy-mini.local", False), ("10.9.9.9", True)]


def test_an_unpinned_hostname_hands_the_sdk_its_resolved_address(sdk, monkeypatch):
    """Review E2: a hostname: is re-resolved, so the SDK gets the IP (the macOS python-.local workaround), never the
    name; only host: is dialled as given."""
    monkeypatch.setattr(reachy_probe, "resolve_ipv4", lambda name, timeout: ROBOT_IP)
    assert ReachyMiniController(hostname="reachy-mini.local")._precheck_daemon("network", 1.0)[0] == ROBOT_IP
    assert ReachyMiniController(host="robot.lan")._precheck_daemon("network", 1.0)[0] == "robot.lan"


def test_d19_raises_before_the_latch_clears_and_undoes_its_own_media_release(sdk, monkeypatch):
    """Review E4: the refusal is raised with motion still latched, and a release made by the refused connect is
    re-acquired by its cleanup."""
    ctl = _pinned()
    assert _connect(sdk, ctl, _sighted(_rest())) is True
    cleared, reacquired = [], []
    real_clear = ReachyMiniController._clear_latch_after_connect
    monkeypatch.setattr(
        ReachyMiniController, "_clear_latch_after_connect", lambda self: cleared.append(1) or real_clear(self)
    )
    monkeypatch.setattr(ReachyMiniController, "_reacquire_media", lambda self, during: reacquired.append(during))
    sdk.rest, sdk.rest_reads = [_rest()], 0
    sdk.mod.ReachyMini.return_value = _mini(_rest(), released=True)  # comes back blind AND released the media
    with pytest.raises(DeviceMediaUnavailable, match="D19"):
        ctl.reconnect(timeout=1.0, max_attempts=1)
    assert cleared == []  # nothing could move on the blind reconnect
    assert reacquired  # the refused connect's own release is undone


def _requests_utils_or_stub(monkeypatch):
    """The real ``requests.utils`` where it is installed, else a stub that never proxies, so a test of the
    ``websockets`` half runs on a lane without ``requests`` instead of skipping (a skip for ``requests`` names no
    required extra, so ``--require-extras`` would let it pass silently)."""
    import importlib
    import importlib.util
    import sys
    import types

    if importlib.util.find_spec("requests") is not None:
        return importlib.import_module("requests.utils")
    stub = types.ModuleType("requests.utils")
    stub.get_environ_proxies = lambda url, no_proxy=None: {}  # type: ignore[attr-defined]
    stub.select_proxy = lambda url, proxies: None  # type: ignore[attr-defined]
    stub.getproxies = stub.proxy_bypass = None  # type: ignore[attr-defined]  # replaced by _no_platform_proxies
    parent = types.ModuleType("requests")
    parent.utils = stub  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "requests", parent)
    monkeypatch.setitem(sys.modules, "requests.utils", stub)
    return stub


def _no_platform_proxies(monkeypatch):
    """Env-only resolution on any host (review W7): a Mac's system proxy must not leak into these tests. Needs the
    real ``websockets`` (the console extra, so a skip here fails a ``--require-extras=console`` lane); ``requests``
    is real where installed, else stubbed (:func:`_requests_utils_or_stub`)."""
    import os
    import urllib.request

    pytest.importorskip("websockets")
    requests_utils = _requests_utils_or_stub(monkeypatch)

    for name in [n for n in os.environ if n.lower().endswith("_proxy")]:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(urllib.request, "getproxies", urllib.request.getproxies_environment)
    monkeypatch.setattr(urllib.request, "proxy_bypass", urllib.request.proxy_bypass_environment)
    monkeypatch.setattr(requests_utils, "getproxies", urllib.request.getproxies_environment)
    monkeypatch.setattr(requests_utils, "proxy_bypass", urllib.request.proxy_bypass_environment)


def _urls(address):
    return f"ws://{address}:8000/ws/sdk", f"http://{address}:8000/"


def _websockets_major() -> int:
    import websockets.version

    return int(str(websockets.version.version).split(".", 1)[0])


def test_sdk_client_proxies_asks_the_real_websockets_and_honours_no_proxy(monkeypatch):
    """The installed ``websockets``' OWN resolver, wherever its version keeps it: the guard that catches the
    resolver moving again (16.0 moved it to ``websockets.proxy``, and the old lookup read that as "direct").
    Before 15.0 ``websockets`` has no proxy support, so it never proxies."""
    _no_platform_proxies(monkeypatch)
    assert maxim_http.sdk_client_proxies(*_urls(ROBOT_IP)).direct
    monkeypatch.setenv("HTTP_PROXY", "http://proxy:3128")
    monkeypatch.setenv("NO_PROXY", ROBOT_IP)
    assert maxim_http.sdk_client_proxies(*_urls(ROBOT_IP)).direct
    found = maxim_http.sdk_client_proxies(*_urls("10.42.0.8"))
    assert not any(u.startswith("websockets") for u in found.unanswered)
    assert any(p.startswith("websockets") for p in found.proxied) is (_websockets_major() >= 15)


def test_sdk_client_proxies_asks_the_real_requests_and_honours_no_proxy(monkeypatch):
    pytest.importorskip("requests.utils")  # the real library, not the stub
    _no_platform_proxies(monkeypatch)
    monkeypatch.setenv("HTTP_PROXY", "http://proxy:3128")
    monkeypatch.setenv("NO_PROXY", ROBOT_IP)
    assert not any(p.startswith("requests") for p in maxim_http.sdk_client_proxies(*_urls(ROBOT_IP)).proxied)
    assert any(p.startswith("requests") for p in maxim_http.sdk_client_proxies(*_urls("10.42.0.8")).proxied)


def test_sdk_client_proxies_reports_a_resolver_that_fails(monkeypatch):
    _no_platform_proxies(monkeypatch)  # DAW1: whatever this box's proxy settings are
    import requests.utils

    def broken(url, no_proxy=None):
        raise OSError("scutil")

    monkeypatch.setattr(requests.utils, "get_environ_proxies", broken)
    found = maxim_http.sdk_client_proxies(*_urls(ROBOT_IP))
    assert not found.direct and any(u.startswith("requests (OSError") for u in found.unanswered)
    refused = reachy_identity.proxy_refusal(ROBOT_IP)
    assert refused is not None and "could not ask" in str(refused) and "NO_PROXY" not in str(refused)
    assert type(refused) is DeviceLocalRefused  # unanswerable clients refuse every robot (#1806 PR 3, DW2-1)


def _hide_websockets_resolvers(monkeypatch, version):
    """No ``get_proxy`` in either module, and the imported ``websockets`` reporting ``version``."""
    import sys

    import websockets.uri
    import websockets.version

    monkeypatch.delattr(websockets.uri, "get_proxy", raising=False)
    monkeypatch.setitem(sys.modules, "websockets.proxy", None)  # import raises ImportError
    monkeypatch.setattr(websockets.version, "version", version)


def test_a_websockets_older_than_15_never_proxies_so_it_dials_direct(monkeypatch):
    """E1/A1/W1: get_proxy arrived with websockets 15 (proxy support itself); 12-14 always dial direct. Decided by
    the installed version, not by the resolver being missing."""
    _no_platform_proxies(monkeypatch)
    _hide_websockets_resolvers(monkeypatch, "14.2")
    monkeypatch.setenv("HTTP_PROXY", "http://proxy:3128")
    monkeypatch.setenv("NO_PROXY", ROBOT_IP)
    assert maxim_http.sdk_client_proxies(*_urls(ROBOT_IP)).direct


@pytest.mark.parametrize("version", ["15.0.1", "16.0", "17.4", "unknown", "15.0rc1", "", "\u0661\u0664.0"])
def test_a_websockets_resolver_that_cannot_be_found_is_unanswered_never_direct(monkeypatch, version):
    """websockets 16.0 moved get_proxy from websockets.uri to websockets.proxy; reading its absence as "<15, never
    proxies" let a proxied robot connection pass as direct. A version with proxy support and no resolver we can
    find is unanswered, so ``proxy_refusal`` refuses."""
    _no_platform_proxies(monkeypatch)
    _hide_websockets_resolvers(monkeypatch, version)
    result = maxim_http.sdk_client_proxies(*_urls(ROBOT_IP))
    assert not result.direct
    assert any(u.startswith("websockets") for u in result.unanswered)
    assert reachy_identity.proxy_refusal(ROBOT_IP) is not None


def test_the_websockets_version_is_the_imported_modules_not_stale_metadata(monkeypatch):
    """A shadowing copy (a vendored or PYTHONPATH websockets over a stale older dist-info) must be judged by what is
    imported: metadata saying 14.2 never turns a 17.4 module whose resolver moved into "direct"."""
    import importlib.metadata

    _no_platform_proxies(monkeypatch)
    _hide_websockets_resolvers(monkeypatch, "17.4")
    real_version = importlib.metadata.version
    monkeypatch.setattr(
        importlib.metadata, "version", lambda name: "14.2" if name == "websockets" else real_version(name)
    )
    result = maxim_http.sdk_client_proxies(*_urls(ROBOT_IP))
    assert not result.direct and any(u.startswith("websockets") for u in result.unanswered)


def test_the_websockets_resolver_comes_from_websockets_proxy_when_it_exists(monkeypatch):
    """16.0+ keeps the resolver in websockets.proxy; it is asked even where websockets.uri has none."""
    import sys
    import types

    _no_platform_proxies(monkeypatch)
    import websockets.uri
    import websockets.version

    monkeypatch.setattr(websockets.version, "version", "16.0")
    monkeypatch.delattr(websockets.uri, "get_proxy", raising=False)
    fake = types.ModuleType("websockets.proxy")
    fake.get_proxy = lambda uri: "socks5h://proxy:1080"  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "websockets.proxy", fake)
    result = maxim_http.sdk_client_proxies(*_urls(ROBOT_IP))
    assert "websockets -> socks5h://proxy:1080" in result.proxied
    assert reachy_identity.proxy_refusal(ROBOT_IP) is not None


def test_a_tunnels_proxy_hint_names_the_tunnels_local_end(monkeypatch):
    monkeypatch.setattr(
        maxim_http,
        "sdk_client_proxies",
        lambda ws_url, http_url: maxim_http.ClientProxies(proxied=("websockets -> http://p:1",)),
    )
    refused = reachy_identity.proxy_refusal("127.0.0.1")
    assert refused is not None and "NO_PROXY=127.0.0.1" in str(refused)


# ─── round-1 folds of the 1b-ii review ───


@pytest.mark.parametrize("wlan_ip", ["reachy-mini.local", "010.042.000.099", "127.0.0.1", "169.254.4.4"])
def test_a_wlan_ip_that_is_not_a_robot_address_never_keeps_media(sdk, monkeypatch, wlan_ip):
    """E2/A2: the SDK signals to the RAW string (GStreamer resolves it again); a name anyone can answer is refused,
    before anything is probed."""
    targets: list[str] = []
    real = reachy_probe.probe_daemon

    def spy(target, **kw):
        targets.append(target)
        return real(target, **kw)

    monkeypatch.setattr(reachy_probe, "probe_daemon", spy)
    sdk.rest = [_rest(wlan_ip=wlan_ip)]
    assert _connect(sdk, _pinned(), _mini(_rest(wlan_ip=wlan_ip))) is True
    assert sdk.mod.ReachyMini.call_args.kwargs["media_backend"] == "no_media"
    assert targets == [ROBOT_IP]


def test_d16_prime_a_network_failure_at_wlan_ip_on_reconnect_is_retried(sdk, monkeypatch):
    """D16' (owner, 2026-11-30): a blip at wlan_ip is DeviceUnreachable, retried; never ends the run."""
    sdk.rest = [_rest(wlan_ip="10.42.0.99")]
    ctl = _pinned()
    assert _connect(sdk, ctl, _sighted(_rest(wlan_ip="10.42.0.99"))) is True
    calls = {"n": 0}

    def tcp(address, port, **_k):
        calls["n"] += 1
        return "connection timeout after 5.0s" if address == "10.42.0.99" else None

    monkeypatch.setattr(reachy_probe, "tcp_connect_error", tcp)
    sdk.rest, sdk.rest_reads = [_rest(wlan_ip="10.42.0.99")], 0
    assert ctl.reconnect(timeout=1.0, max_attempts=2) is False  # retried twice, then degrades as unreachable
    assert ctl._stop_latched is True  # disconnect's latch, not the sticky refusal: the run is not ended
    assert calls["n"] >= 2


def test_d16_a_definite_answer_at_wlan_ip_on_reconnect_ends_the_run(sdk):
    sdk.rest = [_rest(wlan_ip="10.42.0.99")]
    ctl = _pinned()
    assert _connect(sdk, ctl, _sighted(_rest(wlan_ip="10.42.0.99"))) is True
    sdk.rest, sdk.rest_reads = [_rest(wlan_ip="10.42.0.99"), _rest(wlan_ip="10.42.0.99", hardware_id=OTHER)], 0
    with pytest.raises(DeviceMediaUnavailable):
        ctl.reconnect(timeout=1.0, max_attempts=3)


def test_d16_a_run_that_was_already_blind_is_not_ended_by_a_reconnect(sdk):
    """E3/W6: the flag records a real stream, not the requested backend."""
    ctl = _pinned()
    assert _connect(sdk, ctl, _mini(_rest())) is True  # default backend, but the SDK gave no camera or audio
    sdk.rest, sdk.rest_reads = [_rest(wlan_ip=None)], 0
    assert ctl.reconnect(timeout=1.0, max_attempts=1) is True


def test_d16_a_deliberate_connect_after_disconnect_is_a_new_connection(sdk):
    """E3/A5: D16 holds a RECONNECT to the media it had, not a new connect() after disconnect()."""
    ctl = _pinned()
    assert _connect(sdk, ctl, _sighted(_rest())) is True
    ctl.disconnect()
    sdk.rest, sdk.rest_reads = [_rest(wlan_ip=None)], 0
    assert _connect(sdk, ctl, _mini(_rest(wlan_ip=None))) is True
    assert sdk.mod.ReachyMini.call_args.kwargs["media_backend"] == "no_media"


@pytest.mark.parametrize(
    "failure, expected",
    [(maxim_http.HTTPTimeout("_external", message="timed out"), DeviceUnreachable), (503, DeviceMediaUnavailable)],
)
def test_d16_prime_a_reacquire_that_never_answered_is_retried_one_refused_is_proof(sdk, monkeypatch, failure, expected):
    monkeypatch.setattr(maxim_http, "fetch_url", _Acquire(failure))
    ctl = _pinned()
    mini = _sighted(_rest())
    assert _connect(sdk, ctl, mini) is True
    # a release this controller made whose SDK re-acquire at disconnect never landed (a dead link): carried over
    ctl._media_released_by_connect = True
    mini.media_released = True
    mini.acquire_media.side_effect = lambda: None
    sdk.rest, sdk.rest_reads = [_rest(media_released=True)], 0
    if expected is DeviceUnreachable:
        assert ctl.reconnect(timeout=1.0, max_attempts=1) is False
    else:
        with pytest.raises(expected):
            ctl.reconnect(timeout=1.0, max_attempts=1)


def test_doctor_warns_that_a_proxy_will_turn_the_camera_off(monkeypatch):
    """W4/A9: the control path passes (NO_PROXY), but the run will use no_media, which releases the camera."""
    from maxim.doctor import checks
    from maxim.hardware.config import RobotConfig

    monkeypatch.setattr(maxim_http, "sdk_client_proxies", lambda ws_url, http_url: maxim_http.ClientProxies())
    monkeypatch.setattr(maxim_http, "configured_proxies", lambda: ["HTTPS_PROXY"])
    bot = RobotConfig("bot", "reachy_mini", config={"host": ROBOT_IP}, hardware_id=DevicePin(PIN))
    row = checks._pinned_robot_row("robot:bot", bot, _outcome())
    assert row is not None and row.status == "warn" and "no_media" in row.message
    quiet = RobotConfig(
        "bot", "reachy_mini", config={"host": ROBOT_IP, "media_backend": "no_media"}, hardware_id=DevicePin(PIN)
    )
    assert checks._pinned_robot_row("robot:bot", quiet, _outcome()) is None


def test_without_the_sdks_client_libraries_a_pinned_connect_is_refused_not_assumed_direct(monkeypatch):
    """A box without the reachy extra's requests/websockets cannot ask them: fail-closed, with
    the install hint, never "dials direct" and never a NO_PROXY hint."""
    import builtins
    import importlib

    real_import, real_import_module = builtins.__import__, importlib.import_module

    def no_ws(name, *a, **k):
        if name.startswith("websockets"):
            raise ModuleNotFoundError(f"No module named {name!r}")
        return real_import(name, *a, **k)

    def no_requests(name, *a, **k):
        if name.startswith("requests"):
            raise ModuleNotFoundError(f"No module named {name!r}")
        return real_import_module(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", no_ws)
    monkeypatch.setattr(importlib, "import_module", no_requests)
    found = maxim_http.sdk_client_proxies(f"ws://{ROBOT_IP}:8000/ws/sdk", f"http://{ROBOT_IP}:8000/")
    assert not found.direct and len(found.unanswered) == 2
    refused = reachy_identity.proxy_refusal(ROBOT_IP)
    assert refused is not None and "pymaxim[reachy]" in str(refused) and "NO_PROXY" not in str(refused)
