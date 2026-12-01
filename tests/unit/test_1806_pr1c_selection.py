"""#1806 PR 1c: robot selection (approach note §3.1).

``--device`` / ``$MAXIM_DEVICE`` name a robots.yaml entry exactly; ``--unpinned`` is the typed grant; ``--device``
together with ``--robot``/``--robot-name`` is refused; in a registry that pins any robot, a legacy resolution that
does not land on a pinned entry is refused without ``--unpinned``; the re-exec replays only what was typed. Every
refusal is a typed ``DeviceSelectionRefused`` (exit 2), raised before anything is dialled, except D13′'s: a strict
selection whose connect failed ends the run instead of running headless. The resolver is
``hardware/config.py::select_robot`` on the run's ONE read of robots.yaml; the selfy stub runs the real request path.
Nothing here dials or touches a robot.
"""

from __future__ import annotations

import logging
import os
import sys

import pytest

from maxim.exceptions import DeviceConnectRefused, DeviceSelectionRefused
from maxim.hardware.config import RobotRequest, RobotsConfig, robot_request, select_robot
from maxim.hardware.reachy.probe import DialTarget, dial_target

PIN = "0123456789abcdef"
PIN2 = "fedcba9876543210"


def _cfg(**entries) -> RobotsConfig:
    return RobotsConfig.from_dict({"robots": entries})


def _reachy(host: str | None = "10.0.0.9", pin: str | None = None, **extra) -> dict:
    entry: dict = {"type": "reachy_mini", "config": {}}
    if host is not None:
        entry["config"]["host"] = host
    if pin is not None:
        entry["hardware_id"] = pin
    for key, value in extra.items():
        if key in ("primary", "hostname"):
            entry[key] = value
        else:
            entry["config"][key] = value
    return entry


# ── precedence and the conflict (§3.1 "Selection precedence") ─────────────────────────────────────


def test_device_beats_the_environment_and_the_ignored_variable_is_logged(monkeypatch, caplog):
    monkeypatch.setenv("MAXIM_DEVICE", "envbot")
    with caplog.at_level(logging.INFO):
        req = robot_request(device="bob")
    assert (req.device, req.device_source) == ("bob", "--device")
    assert any("$MAXIM_DEVICE='envbot' ignored" in r.getMessage() for r in caplog.records)


def test_a_typed_legacy_name_beats_maxim_device(monkeypatch):
    monkeypatch.setenv("MAXIM_DEVICE", "envbot")
    req = robot_request(typed_name="alice")
    assert req.device is None and req.typed_name == "alice"


def test_maxim_device_alone_is_an_explicit_name(monkeypatch):
    monkeypatch.setenv("MAXIM_DEVICE", "bob")
    req = robot_request()
    assert (req.device, req.device_source) == ("bob", "$MAXIM_DEVICE")


def test_an_empty_maxim_device_is_unset_but_an_empty_device_flag_is_refused(monkeypatch):
    monkeypatch.setenv("MAXIM_DEVICE", "")
    assert robot_request().device is None
    with pytest.raises(DeviceSelectionRefused, match="--device is empty"):
        robot_request(device="")


@pytest.mark.parametrize("name", ["bob", "reachy_mini", "other"])
def test_device_with_any_typed_robot_name_is_refused_whatever_the_values(name):
    with pytest.raises(DeviceSelectionRefused, match="both given"):
        robot_request(device="bob", typed_name=name)


def test_a_selection_refusal_is_a_device_connect_refusal_so_the_run_exits_2():
    from maxim import cli

    assert issubclass(DeviceSelectionRefused, DeviceConnectRefused)
    code = cli._run_stopped_on(DeviceSelectionRefused("unit"), logging.getLogger("t"), verbosity=0)
    assert code == 2


# ── explicit names: strict in ANY registry (§3.1 "The new surfaces are always strict") ─────────────


def test_device_naming_no_entry_is_refused_and_lists_the_entries():
    with pytest.raises(DeviceSelectionRefused, match=r"names no robots.yaml entry \(entries: alpha\)"):
        select_robot(_cfg(alpha=_reachy(pin=PIN)), RobotRequest(device="bob"))


def test_device_never_falls_back_to_the_primary():
    cfg = _cfg(alpha=_reachy(pin=PIN, primary=True))
    with pytest.raises(DeviceSelectionRefused):
        select_robot(cfg, RobotRequest(device="alph"))


def test_device_on_a_pinned_entry_selects_it_by_its_id():
    sel = select_robot(_cfg(bob=_reachy(pin=PIN, robot_name="rosie")), RobotRequest(device="bob"))
    assert (sel.robot_id, sel.daemon_name, sel.source) == ("bob", "rosie", "--device")
    assert sel.entry is not None and sel.entry.hardware_id.is_pinned


def test_device_on_an_unpinned_entry_needs_unpinned_even_with_no_pin_in_the_registry():
    cfg = _cfg(bob=_reachy())
    with pytest.raises(DeviceSelectionRefused, match="is not pinned.*--unpinned"):
        select_robot(cfg, RobotRequest(device="bob"))
    assert select_robot(cfg, RobotRequest(device="bob", unpinned=True)).robot_id == "bob"


def test_maxim_device_is_strict_too(monkeypatch):
    monkeypatch.setenv("MAXIM_DEVICE", "bob")
    with pytest.raises(DeviceSelectionRefused, match=r"\$MAXIM_DEVICE"):
        select_robot(_cfg(bob=_reachy()), robot_request())


@pytest.mark.parametrize("via", ["flag", "env"])
def test_an_addressless_unpinned_entry_is_refused_even_with_unpinned(monkeypatch, via):
    """N6-1 rows: with $MAXIM_ROBOT_NAME=alice, an addressless entry must never be dialled as alice.local."""
    monkeypatch.setenv("MAXIM_ROBOT_NAME", "alice")
    if via == "env":
        monkeypatch.setenv("MAXIM_DEVICE", "bob")
        req = robot_request(unpinned=True)
    else:
        req = robot_request(device="bob", unpinned=True)
    with pytest.raises(DeviceSelectionRefused, match="has no address"):
        select_robot(_cfg(bob=_reachy(host=None)), req)


def test_an_explicit_pinned_entry_never_takes_its_daemon_name_from_the_environment(monkeypatch):
    monkeypatch.setenv("MAXIM_ROBOT_NAME", "alice")
    sel = select_robot(_cfg(bob=_reachy(pin=PIN)), RobotRequest(device="bob"))
    assert sel.daemon_name == "reachy_mini"


def test_hostname_counts_as_an_address():
    sel = select_robot(_cfg(bob=_reachy(host=None, hostname="rosie.lan")), RobotRequest(device="bob", unpinned=True))
    assert sel.robot_id == "bob"


# ── the pinned-registry rule (§3.1), legacy matching otherwise unchanged ───────────────────────────


def test_legacy_runs_in_a_registry_without_a_pin_are_unchanged(monkeypatch):
    cfg = _cfg(alpha=_reachy(), beta=_reachy(host="10.0.0.2"))
    sel = select_robot(cfg, RobotRequest())  # two unmarked robots, no match: today's "not guessing"
    assert sel.entry is None and sel.robot_id == "reachy_mini" and sel.daemon_name == "reachy_mini"
    monkeypatch.setenv("MAXIM_ROBOT_NAME", "nomatch")
    assert select_robot(cfg, RobotRequest()).entry is None


@pytest.mark.parametrize(
    "req",
    [
        RobotRequest(),  # no name, no primary
        RobotRequest(typed_name="nomatch"),  # a legacy name matching nothing (today: nomatch.local)
        RobotRequest(typed_name="plain"),  # an unpinned entry
    ],
)
def test_a_pinned_registry_refuses_a_non_pinned_legacy_resolution_without_unpinned(req):
    cfg = _cfg(pinned=_reachy(pin=PIN), plain=_reachy(host="10.0.0.2"))
    with pytest.raises(DeviceSelectionRefused, match="this registry pins robots") as caught:
        select_robot(cfg, req)
    assert "--unpinned" in caught.value.fix_hint  # the escape, rendered under the message (review A1)
    import dataclasses

    granted = select_robot(cfg, dataclasses.replace(req, unpinned=True))
    assert granted.entry is None or not granted.entry.hardware_id.is_pinned


def test_a_pinned_registry_refuses_maxim_robot_name_matching_nothing(monkeypatch):
    monkeypatch.setenv("MAXIM_ROBOT_NAME", "alice")
    cfg = _cfg(pinned=_reachy(pin=PIN), plain=_reachy(host="10.0.0.2"))  # two robots, no primary: no fallback
    with pytest.raises(DeviceSelectionRefused, match=r"'alice' \(\$MAXIM_ROBOT_NAME\)"):
        select_robot(cfg, RobotRequest())


def test_a_single_pinned_robot_is_still_the_legacy_fallback(monkeypatch):
    """Legacy matching is today's, unchanged (§3.1 v6): a sole entry is the unambiguous primary, and it is pinned."""
    monkeypatch.setenv("MAXIM_ROBOT_NAME", "alice")
    sel = select_robot(_cfg(pinned=_reachy(pin=PIN)), RobotRequest())
    assert sel.entry is not None and sel.entry.robot_id == "pinned"


def test_a_legacy_run_landing_on_a_pinned_entry_connects():
    cfg = _cfg(rosie=_reachy(pin=PIN, primary=True), plain=_reachy(host="10.0.0.2"))
    sel = select_robot(cfg, RobotRequest())  # the explicit primary, which is pinned
    assert sel.entry is not None and sel.entry.robot_id == "rosie" and sel.robot_id == "rosie"
    by_name = select_robot(cfg, RobotRequest(typed_name="rosie")).entry
    assert by_name is not None and by_name.robot_id == "rosie"


def test_a_library_robot_id_override_stays_the_registry_id():
    cfg = _cfg(rosie=_reachy(pin=PIN, primary=True))
    sel = select_robot(cfg, RobotRequest(typed_name="reachy_mini", typed_source="argument", robot_id="mine"))
    assert sel.robot_id == "mine" and sel.entry is not None and sel.entry.robot_id == "rosie"


# ── the address rule (probe.dial_target) ──────────────────────────────────────────────────────────


def test_dial_target_rows():
    assert dial_target(host="1.2.3.4", hostname="x", daemon_name="d", pinned=True) == DialTarget("1.2.3.4", True, True)
    # a hostname: is typed but re-resolved, never dialled as given (review E2)
    assert dial_target(host="", hostname="r.lan", daemon_name="d", pinned=True) == DialTarget("r.lan", False, True)
    assert dial_target(host=None, hostname=None, daemon_name="reachy_mini", pinned=False) == DialTarget(
        "reachy-mini.local", False
    )
    assert dial_target(host=None, hostname=None, daemon_name="reachy_mini", pinned=True) is None
    assert dial_target(host=None, hostname=None, daemon_name=None, pinned=False) is None


# ── the runtime: selfy applies the request on its one read ──────────────────────────────────────


@pytest.fixture
def data_home(tmp_path, monkeypatch):
    from maxim.utils.paths import _reset_caches

    monkeypatch.setenv("MAXIM_DATA_HOME", str(tmp_path))
    _reset_caches()
    yield tmp_path
    _reset_caches()


def _stub(request: RobotRequest | None = None, robot_name: object = "reachy_mini"):
    from maxim.embodied_runtime.selfy import Maxim

    from maxim.embodied_runtime.selfy import LIBRARY_DEFAULT_ROBOT_NAME

    stub = Maxim.__new__(Maxim)
    stub.log = logging.getLogger("test.1806_pr1c")
    stub._capabilities = type("_Caps", (), {})()
    if request is not None and robot_name == "reachy_mini":
        robot_name = LIBRARY_DEFAULT_ROBOT_NAME  # a request carries its own name (review A5)
    stub._init_robot_request(robot_name, request, simulation=False, robot_id=None)
    return stub


def test_device_reaches_the_connect_with_the_entry_its_id_and_its_daemon_name(data_home):
    (data_home / "robots.yaml").write_text(
        "robots:\n"
        "  rosie:\n    type: reachy_mini\n    primary: true\n    hardware_id: '" + PIN + "'\n"
        "    config: {host: 10.0.0.9}\n"
        "  bob:\n    type: reachy_mini\n    hardware_id: '" + PIN2 + "'\n"
        "    hostname: bob.lan\n    config: {robot_name: bobby}\n"
    )
    stub = _stub(robot_request(device="bob"))
    robot_id, robot_type, config = stub._resolve_robot_connection("default")
    assert (robot_id, robot_type) == ("bob", "reachy_mini")
    assert config["robot_name"] == "bobby" and config["hostname"] == "bob.lan" and "host" not in config
    assert stub._resolved_robot_config.robot_id == "bob" and stub.name == "bobby"


def test_the_runtime_applies_the_strict_rule_not_a_legacy_lookup_by_the_same_name(data_home):
    """--device on an unpinned entry in a registry with no pin: a legacy lookup of 'bob' would connect it; the
    request's strict rule refuses it without --unpinned (the runtime must apply the REQUEST, not its name)."""
    (data_home / "robots.yaml").write_text("robots:\n  bob:\n    type: reachy_mini\n    config: {host: 10.0.0.9}\n")
    with pytest.raises(DeviceSelectionRefused, match="is not pinned"):
        _stub(robot_request(device="bob"))._resolve_robot_connection("default")
    robot_id, _, _ = _stub(robot_request(device="bob", unpinned=True))._resolve_robot_connection("default")
    assert robot_id == "bob"


def test_a_refused_selection_raises_out_of_the_runtime_before_any_connect(data_home, monkeypatch):
    (data_home / "robots.yaml").write_text(
        "robots:\n  rosie:\n    type: reachy_mini\n    hardware_id: '" + PIN + "'\n    config: {host: 10.0.0.9}\n"
        "  plain:\n    type: reachy_mini\n    config: {host: 10.0.0.2}\n"
    )
    monkeypatch.setenv("MAXIM_ROBOT_NAME", "alice")
    with pytest.raises(DeviceSelectionRefused, match="this registry pins robots"):
        _stub(robot_name=None)._resolve_robot_connection("default")


def test_a_library_robot_name_is_labelled_as_an_argument(monkeypatch, caplog):
    with caplog.at_level(logging.INFO):
        stub = _stub(robot_name="alice")
    assert stub._robot_request.typed_source == "argument"
    assert any("Robot requested: alice (argument)" in r.getMessage() for r in caplog.records)


# ── the CLI: flags, gate, log, re-exec ────────────────────────────────────────────────────────────


def _args(*argv: str):
    from maxim.cli_parser import _build_parser

    return _build_parser().parse_args(list(argv))


def test_device_and_unpinned_parse_and_device_is_a_typed_run():
    from maxim import cli

    args = _args("--device", "bob", "--unpinned")
    assert (args.device, args.unpinned) == ("bob", True)
    assert cli._requested_run_action(args, ["--device", "bob"], sim_path=None) is True
    assert cli._requested_run_action(_args("--unpinned"), ["--unpinned"], sim_path=None) is False


def test_maxim_device_alone_does_not_start_the_robot_runtime(monkeypatch):
    from maxim import cli

    monkeypatch.setenv("MAXIM_DEVICE", "bob")
    assert cli._requested_run_action(_args(), [], sim_path=None) is False


def test_the_startup_log_names_the_entry_and_its_source(monkeypatch):
    from maxim import cli

    assert cli._robot_name_for_log(_args("--device", "bob", "--unpinned")) == "entry 'bob' (--device, --unpinned)"
    monkeypatch.setenv("MAXIM_DEVICE", "bob")
    assert cli._robot_name_for_log(_args()) == "entry 'bob' ($MAXIM_DEVICE)"
    with pytest.raises(DeviceSelectionRefused):
        cli._robot_name_for_log(_args("--device", "bob", "--robot", "alice"))


def test_the_cli_hands_the_runtime_its_request(monkeypatch):
    import maxim.embodied_runtime.selfy as selfy
    from maxim import cli

    seen = {}

    class _Fake:
        def __init__(self, **kw):
            seen.update(kw)

    monkeypatch.setattr(selfy, "Maxim", _Fake)
    cli._build_robot_runtime(_args("--device", "bob", "--unpinned"), mode="live", epochs=1)
    req = seen["robot_request"]
    assert (req.device, req.device_source, req.unpinned) == ("bob", "--device", True)


def _reexec_argv(monkeypatch, args, environ=None) -> tuple[list[str], dict]:
    from maxim import cli_utils

    captured = {}
    monkeypatch.setattr(os, "execve", lambda exe, argv, env: captured.update(argv=argv, env=env))
    for name, value in (environ or {}).items():
        monkeypatch.setenv(name, value)
    cli_utils.reexec_with_mode(args, mode="live")
    return captured["argv"], captured["env"]


def test_a_device_parent_replays_device_and_unpinned(monkeypatch):
    argv, _ = _reexec_argv(monkeypatch, _args("--device", "bob", "--unpinned"))
    assert argv[argv.index("--device") + 1] == "bob" and "--unpinned" in argv
    assert "--robot-name" not in argv


def test_an_env_only_parent_replays_no_flag_and_the_child_inherits_the_variable(monkeypatch):
    argv, env = _reexec_argv(monkeypatch, _args(), {"MAXIM_DEVICE": "bob"})
    assert "--device" not in argv and "--unpinned" not in argv and "--robot-name" not in argv
    assert env["MAXIM_DEVICE"] == "bob"  # child_env passes it through, so the child resolves the same way


def test_a_typed_unpinned_is_carried_even_when_nothing_resolved(monkeypatch):
    argv, _ = _reexec_argv(monkeypatch, _args("--robot", "alice", "--unpinned"))
    assert argv[argv.index("--robot-name") + 1] == "alice" and "--unpinned" in argv and "--device" not in argv


def test_the_exp49_trial_child_drops_maxim_device(monkeypatch, tmp_path):
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[2] / "scripts" / "exp49" / "run_trials.py"
    spec = importlib.util.spec_from_file_location("_exp49_run_trials_1c", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    monkeypatch.setenv("MAXIM_DEVICE", "bob")
    env = mod._trial_env("A", tmp_path, tmp_path / "t.jsonl", min_confidence=None)
    assert "MAXIM_DEVICE" not in env


# ── review-round folds (Architecture A1-A12, Wire W1-W10) ─────────────────────────────────────────


@pytest.mark.parametrize(
    ("make", "cls", "hint"),
    [
        (lambda: robot_request(device="bob", typed_name="x"), "DeviceSelectionConflict", "not both"),
        (lambda: select_robot(_cfg(a=_reachy(pin=PIN)), RobotRequest(device="bob")), "DeviceNotFound", "spells it"),
        (lambda: select_robot(_cfg(bob=_reachy()), RobotRequest(device="bob")), "DeviceUnpinned", "--unpinned"),
        (
            lambda: select_robot(_cfg(bob=_reachy(host=None)), RobotRequest(device="bob", unpinned=True)),
            "DeviceAddressless",
            "host:",
        ),
    ],
)
def test_each_refusal_names_its_cause_and_a_hint_that_fixes_it(make, cls, hint):
    """A1/W2: one hint for five causes told an operator who typed --unpinned to add --unpinned."""
    with pytest.raises(DeviceSelectionRefused) as caught:
        make()
    assert type(caught.value).__name__ == cls and hint in caught.value.fix_hint
    if cls == "DeviceAddressless":
        assert "--unpinned" not in caught.value.fix_hint


def test_a_library_default_name_is_labelled_default_argument(caplog):
    from maxim.embodied_runtime.selfy import LIBRARY_DEFAULT_ROBOT_NAME

    with caplog.at_level(logging.INFO):
        stub = _stub(robot_name=LIBRARY_DEFAULT_ROBOT_NAME)
    assert stub._robot_request.typed_source == "default argument" and stub.name == "reachy_mini"


def test_a_robot_name_with_a_request_is_a_type_error():
    with pytest.raises(TypeError, match="not both"):
        _stub(RobotRequest(device="bob"), robot_name="alice")


def test_a_primary_landing_is_labelled_as_such():
    sel = select_robot(_cfg(rosie=_reachy(pin=PIN, primary=True)), RobotRequest())
    assert sel.source == "default, then the primary entry"
    assert select_robot(_cfg(reachy_mini=_reachy(pin=PIN)), RobotRequest()).source == "default"


def test_an_outranked_maxim_robot_name_is_logged(monkeypatch, caplog):
    monkeypatch.setenv("MAXIM_ROBOT_NAME", "alice")
    with caplog.at_level(logging.INFO):
        robot_request(device="bob")
    assert any("$MAXIM_ROBOT_NAME='alice' ignored" in r.getMessage() for r in caplog.records)


def test_an_explicit_robot_id_stays_the_registry_id_for_a_device_too():
    sel = select_robot(_cfg(bob=_reachy(pin=PIN)), RobotRequest(device="bob", robot_id="custom"))
    assert sel.robot_id == "custom" and sel.entry is not None and sel.entry.robot_id == "bob"


def test_every_connect_path_carries_hostname():
    from maxim.hardware.config import connect_configured_robots, entry_connect_config, resolve_connection_config

    cfg = _cfg(bob=_reachy(host=None, pin=PIN, hostname="bob.lan"))
    entry = cfg.get("bob")
    assert entry_connect_config(entry, {"robot_name": "r"}) == {"robot_name": "r", "hostname": "bob.lan"}
    assert resolve_connection_config(cfg, "bob")["hostname"] == "bob.lan"

    class _Registry:
        def __init__(self):
            self.configs = []

        def connect_robot(self, **kw):
            self.configs.append(kw["config"])
            return None

    reg = _Registry()
    connect_configured_robots(reg, cfg)
    assert reg.configs[0]["hostname"] == "bob.lan"


def test_selection_strictness_follows_d13_prime():
    assert select_robot(_cfg(bob=_reachy()), RobotRequest(device="bob", unpinned=True)).strict is True
    assert select_robot(_cfg(bob=_reachy()), RobotRequest()).strict is False  # legacy, no pin
    cfg = _cfg(pinned=_reachy(pin=PIN), plain=_reachy(host="10.0.0.2"))
    assert select_robot(cfg, RobotRequest(typed_name="plain", unpinned=True)).strict is True


@pytest.mark.parametrize(
    ("yaml_text", "request_kw", "headless"),
    [
        ("  bob:\n    type: reachy_mini\n    config: {host: 10.0.0.9}\n", {"device": "bob", "unpinned": True}, False),
        ("  bob:\n    type: reachy_mini\n    config: {host: 10.0.0.9}\n", {}, True),
        (
            "  pinned:\n    type: reachy_mini\n    hardware_id: '" + PIN + "'\n    config: {host: 10.0.0.9}\n"
            "  plain:\n    type: reachy_mini\n    config: {host: 10.0.0.2}\n",
            {"typed_name": "plain", "unpinned": True},
            False,
        ),
    ],
)
def test_a_strict_selection_that_does_not_connect_never_runs_headless(
    data_home, monkeypatch, yaml_text, request_kw, headless
):
    """W1 / D13′: only a legacy launch in a registry with no pin keeps the headless fallback."""
    import maxim.embodied_runtime.selfy as selfy

    (data_home / "robots.yaml").write_text("robots:\n" + yaml_text)
    monkeypatch.setattr(selfy._robot_registry, "connect_robot", lambda **kw: None)
    stub = _stub(RobotRequest(**request_kw), robot_name=selfy.LIBRARY_DEFAULT_ROBOT_NAME)
    if headless:
        stub._connect_robot("default", 1.0)
        assert stub._robot is None
    else:
        with pytest.raises(DeviceSelectionRefused, match="never falls back to headless") as caught:
            stub._connect_robot("default", 1.0)
        # the hint fits a failed connect, not "name one with --device" (delta review D1)
        assert "reachable" in caught.value.fix_hint and "never runs headless" in caught.value.fix_hint


def test_d16_reads_the_one_media_record():
    from maxim.hardware.reachy.controller import ReachyMiniController

    ctl = ReachyMiniController()
    ctl._connected_streams = (False, True)
    assert ctl._connected_with_media is True
    ctl._streams_required_on_reconnect = (False, False)
    assert ctl._media_required_on_reconnect is False


def test_the_cli_builds_one_request_per_invocation(monkeypatch, caplog):
    from maxim import cli

    monkeypatch.setenv("MAXIM_DEVICE", "envbot")
    args = _args("--device", "bob")
    with caplog.at_level(logging.INFO):
        first = cli._robot_name_for_log(args)
        assert cli._robot_request_from_args(args) is cli._robot_request_from_args(args)
    assert first == "entry 'bob' (--device)"
    assert sum("ignored" in r.getMessage() and "MAXIM_DEVICE" in r.getMessage() for r in caplog.records) == 1


def test_an_onboard_localhost_only_entry_is_not_addressless():
    """Review E1: a non-tunnel localhost_only entry dials 127.0.0.1, so --device ... --unpinned connects it."""
    cfg = _cfg(onboard={"type": "reachy_mini", "config": {"connection_mode": "localhost_only"}})
    assert select_robot(cfg, RobotRequest(device="onboard", unpinned=True)).robot_id == "onboard"
    tunnel = _cfg(t={"type": "reachy_mini", "config": {"connection_mode": "localhost_only", "tunnel": True}})
    with pytest.raises(DeviceSelectionRefused, match="has no address"):
        select_robot(tunnel, RobotRequest(device="t", unpinned=True))


def test_a_library_robot_id_reaches_the_registry_through_the_runtime(data_home):
    """Review E3: Maxim(robot_id=) is carried into the request and is the registry id."""
    from maxim.embodied_runtime.selfy import Maxim

    (data_home / "robots.yaml").write_text("robots:\n  bob:\n    type: reachy_mini\n    config: {host: 10.0.0.9}\n")
    stub = Maxim.__new__(Maxim)
    stub.log = logging.getLogger("test.1806_pr1c")
    stub._init_robot_request("bob", None, simulation=False, robot_id="mine")
    robot_id, _, _ = stub._resolve_robot_connection("default")
    assert robot_id == "mine" and stub._resolved_robot_config.robot_id == "bob"


def test_the_stable_connect_says_it_is_unpinned(monkeypatch, caplog):
    """Review E5 (W-4): maxim.connect logs that robots.yaml and its pins are not read; not for a simulated robot."""
    from maxim import api
    from maxim.hardware.registry import RobotRegistry

    monkeypatch.setattr(api, "_engage_offline", lambda: None)
    monkeypatch.setattr(RobotRegistry, "get_controller_types", lambda self: ["reachy_mini", "simulated"])
    monkeypatch.setattr(RobotRegistry, "connect_robot", lambda self, **kw: object())
    with caplog.at_level(logging.INFO, logger="maxim.api"):
        api.connect("reachy_mini")
        api.connect("simulated")
    lines = [r.getMessage() for r in caplog.records if "unpinned connect" in r.getMessage()]
    assert len(lines) == 1 and "maxim.connect('reachy_mini')" in lines[0]
