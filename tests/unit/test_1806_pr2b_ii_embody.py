"""#1806 PR 2b-ii: ``maxim.devices.plan_launch``, the ``LaunchPlan`` hand-off and ``maxim embody`` (approach note §3a,
D29, D30).

Every network seam is a fake (``probe.probe_daemon`` is patched by the 1d-ii ``probes`` fixture); nothing dials, and
no test launches a run: the launch is checked at ``cli._parsed_launch``, where the plan becomes the run's ``args``,
and at ``select_robot``/``resolve_robot_connection``, which the run's connect calls.
"""

from __future__ import annotations

import copy
import logging
import os
import pickle
from types import SimpleNamespace

import pytest

from maxim import cli, cli_signals, cli_utils, devices
from maxim.cli_device import plan_embody
from maxim.cli_parser import _build_parser
from maxim.exceptions import (
    DeviceConfigRefused,
    DeviceSelectionRefused,
    DeviceUnpinned,
    DeviceUnreachable,
    InvalidConfigError,
    RobotsConfigError,
)
from maxim.hardware.config import RobotRequest, load_robots_config, resolve_robot_connection, select_robot
from maxim.hardware.devices_types import LaunchPlan
from maxim.hardware.reachy import probe as reachy_probe
from maxim.modes.definitions import EMBODIED_RUN_MODES, HEAD_STILL_RUN_MODES
from tests.unit.test_1806_devices_api import HOST, PIN, _outcome, data_home, probes  # noqa: F401 (fixtures)

CACHED = "192.0.2.77"
LOCAL_LLM = "gemma-2b-it"  # builtin profiles: one local, one cloud
CLOUD_LLM = "claude-sonnet-4-6"
LOG = logging.getLogger("test")


@pytest.fixture
def rosie(data_home, probes, monkeypatch):  # noqa: F811 (the imported fixtures)
    """A pinned entry whose daemon answers at its host; ``MAXIM_LLM_PROFILE`` pins a known local profile (the CLI reads
    it; ``plan_launch`` itself is handed the pin)."""
    monkeypatch.setenv("MAXIM_LLM_PROFILE", LOCAL_LLM)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("MAXIM_DEVICE", raising=False)
    calls, answers = probes
    answers[HOST] = _outcome(HOST)
    return data_home, calls, answers


def _write(home, text: str) -> None:
    (home / "robots.yaml").write_text(text)


def _no_media(home) -> None:
    text = (home / "robots.yaml").read_text()
    _write(home, text.replace(f"config: {{host: {HOST}}}", f"config: {{host: {HOST}, media_backend: no_media}}", 1))


SAVED = f"""robots:
  rosie:
    type: reachy_mini
    hardware_id: "{PIN}"
    config: {{host: {HOST}}}
    launch: {{mode: sleep, llm: gemma-7b-it, interactive: false}}
"""


# ── plan_launch: the plan ────────────────────────────────────────────────────────────────────────


def test_a_pinned_plan_is_verified_and_requires_the_camera(rosie) -> None:
    plan = devices.plan_launch("rosie")
    assert (plan.name, plan.mode, plan.mode_source) == ("rosie", "exploration", "default")
    assert (plan.device.address, plan.device.verified, plan.preflight) == (HOST, True, "verified")
    assert plan.media_required and plan.head_moves
    assert (plan.operational_mode, plan.operational_source) == ("active", "run mode")
    assert (plan.llm, plan.llm_profile, plan.llm_cloud, plan.llm_source) == (None, None, None, "not pinned")
    assert plan.warnings == ()


def test_saved_launch_defaults_apply_and_typed_values_beat_them(rosie) -> None:
    home, _calls, _answers = rosie
    _write(home, SAVED)
    plan = devices.plan_launch("rosie")
    assert (plan.mode, plan.mode_source, plan.llm, plan.llm_source, plan.interactive) == (
        "sleep",
        "launch:",
        "gemma-7b-it",
        "launch:",
        False,
    )
    assert not plan.head_moves  # sleep keeps the head still
    assert plan.media_required  # D30: carried into a later switch to live, though sleep does not check it
    typed = devices.plan_launch("rosie", mode="live", llm="gemma-7b-it", interactive=True)
    assert (typed.mode, typed.mode_source, typed.llm_source, typed.interactive) == ("live", "typed", "typed", True)


def test_no_media_clears_the_camera_requirement_in_every_mode(rosie) -> None:
    for mode in sorted(EMBODIED_RUN_MODES):
        assert devices.plan_launch("rosie", mode=mode).media_required, mode
        assert not devices.plan_launch("rosie", mode=mode, no_media=True).media_required, mode


@pytest.mark.parametrize("mode", ["agentic", "passive", "server"])
def test_a_mode_that_never_opens_the_robot_is_refused(rosie, mode) -> None:
    with pytest.raises(InvalidConfigError, match="embodied run mode"):
        devices.plan_launch("rosie", mode=mode)


def test_an_unknown_operational_mode_is_refused(rosie) -> None:
    with pytest.raises(InvalidConfigError, match="operational mode"):
        devices.plan_launch("rosie", operational_mode="godmode")


def test_a_typed_grant_is_typed_and_otherwise_the_run_mode_implies_it(rosie) -> None:
    plan = devices.plan_launch("rosie", operational_mode="singularity")
    assert (plan.operational_mode, plan.operational_source) == ("singularity", "typed")
    assert devices.plan_launch("rosie", mode="reflection").operational_mode == "passive"


def test_the_llm_line_is_the_runs_profile_and_its_cloud_flag(rosie, monkeypatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "unit")
    monkeypatch.setattr("maxim.models.language.config.missing_backend_dependency", lambda backend: None)
    plan = devices.plan_launch("rosie", llm=CLOUD_LLM)
    assert (plan.llm_profile, plan.llm_cloud) == (CLOUD_LLM, True)
    pinned = devices.plan_launch("rosie", pinned_llm=(CLOUD_LLM, "maxim config llm.profile"))
    assert (pinned.llm, pinned.llm_profile, pinned.llm_cloud, pinned.llm_source) == (
        None,
        CLOUD_LLM,
        True,
        "maxim config llm.profile",
    )
    typed = devices.plan_launch("rosie", llm=LOCAL_LLM, pinned_llm=(CLOUD_LLM, "MAXIM_LLM_PROFILE"))
    assert (typed.llm_profile, typed.llm_cloud, typed.llm_source) == (LOCAL_LLM, False, "typed")


def test_a_pinned_llm_the_run_could_not_load_is_refused(rosie) -> None:
    """Delta review: a pin the plan names is checked as a typed one is (no ANTHROPIC_API_KEY in ``rosie``)."""
    with pytest.raises(InvalidConfigError, match="maxim config llm.profile"):
        devices.plan_launch("rosie", pinned_llm=(CLOUD_LLM, "maxim config llm.profile"))


def test_a_cloud_llm_without_its_sdk_is_refused_before_the_plan(rosie, monkeypatch) -> None:
    """Delta review (all three lenses): the plan and every launch path ask the one check, the SDK included."""
    from maxim.api import _validate_model
    from maxim.exceptions import ConfigurationError

    monkeypatch.setenv("ANTHROPIC_API_KEY", "unit")
    monkeypatch.setattr(
        "maxim.models.language.config.missing_backend_dependency", lambda backend: ("anthropic", "llm-anthropic")
    )
    with pytest.raises(InvalidConfigError, match="'anthropic' package"):
        devices.plan_launch("rosie", llm=CLOUD_LLM)
    with pytest.raises(SystemExit, match="'anthropic' package"):
        cli_utils.normalize_args(_build_parser().parse_args(["--llm", CLOUD_LLM]))
    with pytest.raises(ConfigurationError, match="'anthropic' package"):
        _validate_model(CLOUD_LLM)


@pytest.mark.parametrize("llm, why", [("no-such-profile", "unknown LLM profile"), (CLOUD_LLM, "ANTHROPIC_API_KEY")])
def test_an_llm_the_run_could_not_load_is_refused_before_the_plan(rosie, llm, why) -> None:
    with pytest.raises(InvalidConfigError, match=why):
        devices.plan_launch("rosie", llm=llm)
    home, _calls, _answers = rosie
    _write(home, SAVED.replace("gemma-7b-it", llm))
    with pytest.raises(InvalidConfigError, match="launch.llm"):
        devices.plan_launch("rosie")


def test_head_still_modes_match_the_runtime_wake_rule() -> None:
    """The plan's "head moves" must be what ``live`` does: no wake-up motion and no agent loop in exactly these."""
    from maxim.embodied_runtime.media_loop import MediaLoopMixin

    for mode in sorted(EMBODIED_RUN_MODES):
        started: list[str] = []
        runtime = SimpleNamespace(
            mode=mode, requested_mode=mode, log=LOG, _start_agentic_runtime=lambda: started.append("loop")
        )
        wakes = MediaLoopMixin._effective_wake_up(runtime, True)  # type: ignore[arg-type]
        MediaLoopMixin._start_agentic_unless_head_still(runtime, mode)  # type: ignore[arg-type]
        moves = mode not in HEAD_STILL_RUN_MODES
        assert (wakes, bool(started)) == (moves, moves), mode


# ── plan_launch: the preflight ───────────────────────────────────────────────────────────────────


def test_an_unpinned_entry_needs_the_grant(rosie) -> None:
    with pytest.raises(DeviceUnpinned):
        devices.plan_launch("carl")


@pytest.mark.parametrize(
    "over, why",
    [
        ({"era": "minor_drift", "daemon_version": (1, 7), "version": "1.7.0"}, "minor-version mismatch"),
        ({"state": "starting"}, "not 'running'"),
        ({"era": "era_mismatch", "daemon_version": (1, 4), "version": "1.4.0"}, "era mismatch"),
    ],
)
def test_preflight_refuses_an_unpinned_daemon_as_step_2_says(rosie, over, why) -> None:
    """``resolve`` only reports these for an unpinned entry; the preflight refuses them (§3a step 2), typed as the
    pinned connect types them: an SDK version drift is a local setting with the pip fix, a stopped daemon is not."""
    _home, _calls, answers = rosie
    answers[HOST] = _outcome(HOST, hardware_id=None, **over)
    expected = DeviceUnreachable if "state" in over else DeviceConfigRefused
    with pytest.raises(expected, match=why) as caught:
        devices.plan_launch("carl", unpinned=True)
    assert ("pip install" in str(caught.value)) == (expected is DeviceConfigRefused)


def test_an_unpinned_reachable_daemon_plans_without_an_identity(rosie) -> None:
    _home, _calls, answers = rosie
    answers[HOST] = _outcome(HOST, hardware_id=None)
    plan = devices.plan_launch("carl", unpinned=True)
    assert plan.preflight == "reachable, no identity check" and plan.unpinned
    assert any("UNPINNED" in line for line in plan.lines())


def test_an_unpinned_ipv6_host_is_not_probed_and_says_so(rosie) -> None:
    _home, _calls, answers = rosie
    answers[HOST] = reachy_probe.ProbeOutcome(target=HOST, failure="unsupported", error="IPv6")
    assert devices.plan_launch("carl", unpinned=True).preflight.startswith("not probed (IPv6")


def test_a_tunnel_entry_is_not_probed_and_says_so(rosie) -> None:
    _home, calls, _answers = rosie
    plan = devices.plan_launch("tunny")
    assert calls == [] and plan.preflight == "checked at connect (tunnel)"
    assert any("tunnel" in w for w in plan.warnings)
    assert not devices.plan_launch("tunny", no_media=True).warnings


def test_a_simulated_entry_is_not_probed(rosie) -> None:
    _home, calls, _answers = rosie
    assert devices.plan_launch("sim", unpinned=True).preflight == "not probed" and calls == []


def test_media_warnings(rosie) -> None:
    home, _calls, answers = rosie
    _no_media(home)
    assert "the connect will refuse" in devices.plan_launch("rosie").warnings[0]
    assert "without the camera" in devices.plan_launch("rosie", no_media=True).warnings[0]
    assert "a switch to live" in devices.plan_launch("rosie", mode="sleep").warnings[0]  # D30: carried
    assert devices.plan_launch("rosie", mode="sleep", no_media=True).warnings == ()
    answers[HOST] = _outcome(HOST, media_released=True)
    assert any("media released" in w for w in devices.plan_launch("rosie").warnings)


# ── the LaunchPlan type ──────────────────────────────────────────────────────────────────────────


def test_launch_plan_is_frozen_with_a_read_only_extra(rosie) -> None:
    plan = devices.plan_launch("rosie")
    with pytest.raises(AttributeError):
        plan.mode = "live"  # type: ignore[misc]
    with pytest.raises(ValueError, match="collide"):
        LaunchPlan(extra={"mode": "x"})
    with pytest.raises(TypeError):
        LaunchPlan(extra={"a": 1}).extra["b"] = 2  # type: ignore[index]
    assert copy.deepcopy(plan) == plan and pickle.loads(pickle.dumps(plan)) == plan


def test_the_plan_block_names_what_the_run_will_do(rosie) -> None:
    lines = "\n".join(devices.plan_launch("rosie").lines())
    for expected in (
        HOST,
        PIN,
        "exploration (default)",
        "active (run mode)",
        "yes (wake-up",
        "not pinned: chosen when the run starts",
        "camera required live at connect",
    ):
        assert expected in lines
    pinned = "\n".join(devices.plan_launch("rosie", pinned_llm=(LOCAL_LLM, "MAXIM_LLM_PROFILE")).lines())
    assert f"{LOCAL_LLM}, local model (MAXIM_LLM_PROFILE)" in pinned
    sleep = "\n".join(devices.plan_launch("rosie", mode="sleep").lines())
    assert "no (until a wake word)" in sleep and "once the run switches to live" in sleep
    assert "camera not required" in "\n".join(devices.plan_launch("rosie", no_media=True).lines())


# ── save_launch_defaults ────────────────────────────────────────────────────────────────────────


def test_save_launch_defaults_writes_only_the_given_values(rosie) -> None:
    home, _calls, _answers = rosie
    _write(home, SAVED)
    entry = devices.save_launch_defaults("rosie", mode="live")
    assert dict(entry.launch) == {"mode": "live", "llm": "gemma-7b-it", "interactive": False}
    assert "operational_mode" not in (home / "robots.yaml").read_text()


def test_save_launch_defaults_refuses_a_mode_the_loader_refuses(rosie) -> None:
    home, _calls, _answers = rosie
    before = (home / "robots.yaml").read_text()
    with pytest.raises(RobotsConfigError, match="embodied run mode"):
        devices.save_launch_defaults("rosie", mode="agentic")
    assert (home / "robots.yaml").read_text() == before
    with pytest.raises(ValueError):
        devices.save_launch_defaults("rosie")


def test_save_launch_defaults_refuses_an_entry_changed_since_the_plan(rosie) -> None:
    home, _calls, _answers = rosie
    planned = devices.plan_launch("rosie").device.entry
    _write(home, (home / "robots.yaml").read_text().replace(HOST, "192.0.2.11", 1))
    with pytest.raises(RobotsConfigError, match="changed"):
        devices.save_launch_defaults("rosie", mode="live", expected=planned)


def test_a_hand_written_agentic_launch_mode_is_refused_at_load(rosie) -> None:
    home, _calls, _answers = rosie
    _write(home, SAVED.replace("mode: sleep", "mode: agentic"))
    with pytest.raises(RobotsConfigError, match="launch.mode"):
        load_robots_config()


# ── the typed carry (D29): nothing re-resolved ───────────────────────────────────────────────────


def _carried(plan: LaunchPlan) -> RobotRequest:
    return RobotRequest(device=plan.name, device_source="maxim embody", verified=plan.device)


def test_the_launch_connects_the_entry_it_planned_at_the_verified_address(rosie) -> None:
    _home, _calls, answers = rosie
    # host: is down, so the plan verified the identity's last address; the launch dials that one, not host:
    del answers[HOST]
    answers[CACHED] = _outcome(CACHED)
    from maxim.hardware import device_state
    from maxim.hardware.devices_types import DevicePin

    device_state.record_last_good(DevicePin(PIN), CACHED)
    plan = devices.plan_launch("rosie")
    assert plan.device.address == CACHED
    selection, _type, config = resolve_robot_connection(_carried(plan), "default", log=LOG)
    assert selection.robot_id == "rosie" and config["host"] == CACHED


def test_an_entry_edited_after_the_plan_refuses_the_launch(rosie) -> None:
    home, _calls, _answers = rosie
    plan = devices.plan_launch("rosie")
    select_robot(load_robots_config(), _carried(plan))  # unchanged: selected
    _write(home, (home / "robots.yaml").read_text().replace(HOST, "192.0.2.11", 1))
    with pytest.raises(DeviceSelectionRefused, match="changed after maxim embody"):
        select_robot(load_robots_config(), _carried(plan))


def test_a_plan_is_dialled_only_for_the_entry_it_planned(rosie) -> None:
    """Review S3: the rule is in the type, so no request can carry one entry's address under another selection."""
    plan = devices.plan_launch("rosie")
    for other in ({"device": "carl"}, {"typed_name": "rosie"}, {}):
        with pytest.raises(ValueError, match="verified"):
            RobotRequest(**other, verified=plan.device)  # type: ignore[arg-type]


def test_a_tunnel_plan_leaves_the_address_as_configured(rosie) -> None:
    plan = devices.plan_launch("tunny")
    _sel, _type, config = resolve_robot_connection(_carried(plan), "default", log=LOG)
    assert config["host"] == HOST and config["tunnel"] is True


@pytest.mark.parametrize("link", ["localhost_only", "tunnel"])
def test_only_a_networked_plan_overrides_the_dialled_host(link) -> None:
    """A ``localhost_only`` plan resolves at loopback: carrying that as ``host:`` would dial the wrong thing."""
    from maxim.hardware.config import _dial_verified_address
    from maxim.hardware.devices_types import DeviceEntry, ResolvedDevice

    config = {"connection_mode": "localhost_only"} if link == "localhost_only" else {"host": HOST, "tunnel": True}
    planned = ResolvedDevice(entry=DeviceEntry(name="x", link=link), address="127.0.0.1")
    assert _dial_verified_address(dict(config), planned) == config
    networked = ResolvedDevice(entry=DeviceEntry(name="x", link="network"), address=CACHED)
    assert _dial_verified_address({"host": HOST}, networked) == {"host": CACHED}


# ── maxim embody: the CLI ────────────────────────────────────────────────────────────────────────


def test_dry_run_prints_the_plan_and_stops(rosie, capsys) -> None:
    assert plan_embody(["rosie", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert HOST in out and f"{LOCAL_LLM}, local model (MAXIM_LLM_PROFILE)" in out and "nothing moved" in out


@pytest.fixture
def config_home(rosie, tmp_path, monkeypatch):
    """``rosie`` with no ``MAXIM_LLM_PROFILE`` and its own config.json."""
    from maxim.runtime.config_loader import reset_config_cache

    monkeypatch.delenv("MAXIM_LLM_PROFILE", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    reset_config_cache()
    yield rosie
    reset_config_cache()


def test_a_maxim_config_pin_is_the_llm_the_plan_names(config_home, monkeypatch, capsys) -> None:
    """Delta review (all three lenses): ``maxim config set llm.profile`` is the model the run serves, so the plan
    names it, cloud flag included, and refuses it when the run could not load it."""
    from maxim.runtime.config_writer import set_field

    set_field("llm.profile", CLOUD_LLM)
    assert plan_embody(["rosie", "--dry-run"]) == 2  # no ANTHROPIC_API_KEY
    assert "maxim config llm.profile" in capsys.readouterr().err
    monkeypatch.setenv("ANTHROPIC_API_KEY", "unit")
    monkeypatch.setattr("maxim.models.language.config.missing_backend_dependency", lambda backend: None)
    assert plan_embody(["rosie", "--dry-run"]) == 0
    assert f"{CLOUD_LLM}, cloud model (maxim config llm.profile)" in capsys.readouterr().out


@pytest.mark.parametrize("site", ["cli", "agentic_runtime"])
def test_a_gpu_less_fallback_keeps_a_maxim_config_pin(config_home, monkeypatch, site) -> None:
    """Delta round 2 (Executor): on a GPU-less host the served model comes from the environment alone, so both CPU
    fallbacks export a ``maxim config`` pin instead of writing their own default over it; the plan's claim that a
    pin is the run's model rests on it."""
    from maxim.embodied_runtime import agentic_runtime
    from maxim.runtime.config_loader import resolve_setting
    from maxim.runtime.config_writer import set_field

    monkeypatch.setattr("maxim.models.language.config.configured_profile_uses_llama_cpp", lambda: False)
    monkeypatch.setattr(agentic_runtime, "is_gpu_available", lambda: False)
    monkeypatch.delenv("MAXIM_LLM_N_GPU_LAYERS", raising=False)

    def fallback() -> None:
        if site == "cli":
            cli_utils.configure_cpu_fallback_model(LOG)
        else:
            agentic_runtime.AgenticRuntimeMixin._apply_llm_backend_fallback(SimpleNamespace(log=LOG))

    fallback()
    assert os.environ["MAXIM_LLM_PROFILE"] == "smollm-1.7b-instruct"  # nothing pinned: the CPU default
    monkeypatch.delenv("MAXIM_LLM_PROFILE")
    set_field("llm.profile", LOCAL_LLM)
    fallback()
    assert os.environ["MAXIM_LLM_PROFILE"] == LOCAL_LLM
    assert resolve_setting("llm.profile") == (LOCAL_LLM, "config")  # still config's own, not an operator export


@pytest.mark.parametrize("built_first", [True, False])
def test_an_exported_config_pin_is_undone_by_a_config_write(config_home, built_first) -> None:
    """Delta rounds 3 and 4 (Executor + Wire): the fallback's export is the projection's own write (#1411), so a later
    config write is served, before the first router build too, and ``resolve_setting`` never names a model the router
    does not serve."""
    from maxim.runtime.config_loader import resolve_setting
    from maxim.runtime.config_writer import set_field
    from maxim.runtime.lane_backends import _project_lane_env_for_build, apply_llm_profile_pin
    from maxim.runtime.lane_models import build_profile

    set_field("llm.profile", LOCAL_LLM)
    assert apply_llm_profile_pin() and os.environ["MAXIM_LLM_PROFILE"] == LOCAL_LLM
    if built_first:
        _project_lane_env_for_build(None)
    set_field("llm.profile", "gemma-7b-it")
    _project_lane_env_for_build(None)
    # served == reported (the projection's own re-export reports as env, as it always has)
    assert resolve_setting("llm.profile")[0] == build_profile(None) == "gemma-7b-it"


def test_an_operator_export_after_a_fallback_reads_as_the_operators(config_home, monkeypatch) -> None:
    """Delta round 3 (Wire): no mark outlives the write it describes, so the operator's own export of the same name
    is still the operator's."""
    from maxim.runtime.config_loader import resolve_setting
    from maxim.runtime.config_writer import set_field
    from maxim.runtime.lane_backends import _reset_lane_env_applied, apply_llm_profile_pin

    set_field("llm.profile", LOCAL_LLM)
    apply_llm_profile_pin()
    _reset_lane_env_applied()  # what the autouse scrub does between tests
    monkeypatch.setenv("MAXIM_LLM_PROFILE", LOCAL_LLM)
    assert resolve_setting("llm.profile") == (LOCAL_LLM, "env")


def test_the_cloud_auto_detect_pick_is_named_as_such(config_home, monkeypatch, capsys) -> None:
    """Delta round 2 (Executor): C7a runs before the plan and exports its pick; the plan names the model the run
    serves and says the auto-detect chose it, not the operator."""
    monkeypatch.setattr("maxim.models.language.config.missing_backend_dependency", lambda backend: None)
    for name in ("MAXIM_LLM_ENABLED", "MAXIM_LLM_CLOUD_ENABLED", "MAXIM_MAX_CLOUD_LANES"):
        monkeypatch.delenv(name, raising=False)
    for name in ("MAXIM_LLM_REDACTION_POLICY", "MAXIM_CLOUD_SESSION_BUDGET", "MAXIM_LANE_LARGE_REMOTE_URL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MAXIM_ROLE", "solo")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "unit")
    monkeypatch.setenv("MAXIM_LLM_PROFILE", "")
    monkeypatch.delenv("MAXIM_LLM_PROFILE")
    cli_utils.configure_cloud_solo_auto_detect(LOG)
    picked = os.environ["MAXIM_LLM_PROFILE"]
    assert plan_embody(["rosie", "--dry-run"]) == 0
    assert f"{picked}, cloud model (cloud API key auto-detect)" in capsys.readouterr().out


def test_with_no_pin_the_plan_names_no_model(config_home, capsys) -> None:
    """Delta review: with nothing pinned the run chooses at start (here from the persisted model), which the plan
    cannot read without side effects; it says so rather than name a model the run will not serve."""
    from maxim.runtime.lane_backends import _write_persisted_model

    _write_persisted_model(CLOUD_LLM)
    assert plan_embody(["rosie", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "llm          not pinned: chosen when the run starts" in out and CLOUD_LLM not in out


def test_the_cli_prints_the_plans_warnings(rosie, capsys) -> None:
    home, _calls, _answers = rosie
    _no_media(home)
    assert plan_embody(["rosie", "--dry-run"]) == 0
    assert "warning: the entry sets media_backend: no_media" in capsys.readouterr().err


@pytest.mark.parametrize(
    "argv",
    [
        ["nobody"],
        ["carl"],
        ["rosie", "--mode", "agentic"],
        ["rosie", "--llm", "no-such-profile"],
        ["rosie", "--bogus"],
        [],
        ["rosie", "--save-defaults"],
    ],
)
def test_refusals_and_usage_errors_exit_2(rosie, argv, capsys) -> None:
    assert plan_embody(argv) == 2


def test_a_refused_llm_is_never_saved(rosie, capsys) -> None:
    home, _calls, _answers = rosie
    before = (home / "robots.yaml").read_text()
    assert plan_embody(["rosie", "--llm", "no-such-profile", "--save-defaults"]) == 2
    assert (home / "robots.yaml").read_text() == before


def test_help_exits_0(capsys) -> None:
    assert plan_embody(["--help"]) == 0
    assert "usage: maxim embody" in capsys.readouterr().out


def test_save_defaults_with_dry_run_saves_and_stops(rosie, capsys) -> None:
    assert plan_embody(["rosie", "--mode", "live", "--save-defaults", "--dry-run"]) == 0
    assert devices.get("rosie").launch["mode"] == "live"


def test_save_defaults_refuses_an_entry_edited_after_the_cli_planned_it(rosie, monkeypatch, capsys) -> None:
    """Delta review (Executor): the CLI saves against the entry it planned, not a fresh read."""
    home, _calls, _answers = rosie
    real = devices.plan_launch

    def plan_then_edit(*args, **kwargs):
        plan = real(*args, **kwargs)
        _write(home, (home / "robots.yaml").read_text().replace(f"host: {HOST}", f"host: {CACHED}", 1))
        return plan

    monkeypatch.setattr(devices, "plan_launch", plan_then_edit)
    assert plan_embody(["rosie", "--mode", "live", "--save-defaults", "--dry-run"]) == 2
    assert "mode" not in devices.get("rosie").launch


def test_save_defaults_then_launches_the_entry_as_saved(rosie, capsys) -> None:
    """Review B1 (all three lenses): the run's own save must not read as an edit made after the plan."""
    args, stop = cli._parsed_launch(["embody", "rosie", "--mode", "live", "--save-defaults"])
    assert stop is None and devices.get("rosie").launch["mode"] == "live"
    selection = select_robot(load_robots_config(), args._robot_request)
    assert selection.robot_id == "rosie"


def test_embody_is_adopted_as_the_runs_typed_settings(rosie) -> None:
    args, stop = cli._parsed_launch(
        ["embody", "rosie", "--operational-mode", "singularity", "--llm", "gemma-7b-it", "--mode", "sleep"]
    )
    assert stop is None
    assert cli_signals._mode == "non_sim"  # the run-mode declaration moved into _parsed_launch (#1344)
    assert (args.device, args.mode, args.require_media, args.operational_mode, args.language_model) == (
        "rosie",
        "sleep",  # never the parser's exploration default: the plan said the head stays still (review E3)
        True,
        "singularity",
        "gemma-7b-it",
    )
    assert args._persist_language_model is True and args.unpinned is False
    request = args._robot_request
    assert request.device_source == "maxim embody" and request.verified == args._launch_plan.device
    assert request.media_required and cli._robot_request_from_args(args) is request


def test_saved_launch_values_are_adopted_but_the_llm_is_not_persisted(rosie) -> None:
    home, _calls, _answers = rosie
    _write(home, SAVED)
    args, stop = cli._parsed_launch(["embody", "rosie"])
    assert stop is None
    assert (args.mode, args.interactive, args.language_model, args._persist_language_model) == (
        "sleep",
        "false",
        "gemma-7b-it",
        False,
    )


def test_an_unpinned_grant_is_adopted_and_replayed(rosie, monkeypatch) -> None:
    _home, _calls, answers = rosie
    answers[HOST] = _outcome(HOST, hardware_id=None)
    args, stop = cli._parsed_launch(["embody", "carl", "--unpinned", "--interactive", "true"])
    assert stop is None and args.unpinned is True and args.interactive == "true"
    assert "--unpinned" in _reexec(monkeypatch, args, "sleep")


def test_a_run_mode_default_grant_stays_implied(rosie) -> None:
    args, stop = cli._parsed_launch(["embody", "rosie", "--no-media"])
    assert stop is None and args.operational_mode is None and args.require_media is False


def test_embody_dry_run_and_refusal_stop_the_launch(rosie, capsys) -> None:
    assert cli._parsed_launch(["embody", "rosie", "--dry-run"]) == (None, 0)
    assert cli._parsed_launch(["embody", "nobody"]) == (None, 2)


def test_an_outranked_device_variable_is_logged(rosie, monkeypatch, caplog) -> None:
    monkeypatch.setenv("MAXIM_DEVICE", "carl")
    with caplog.at_level(logging.INFO):
        args, _stop = cli._parsed_launch(["embody", "rosie"])
    assert args._robot_request.device == "rosie" and "ignored" in caplog.text


def test_the_grant_checks_still_need_a_chosen_mode_without_embody(capsys) -> None:
    argv = ["--operational-mode", "active"]
    assert cli._preflight_args(_build_parser().parse_args(argv), argv) == 2


def _reexec(monkeypatch, args, mode: str) -> list[str]:
    captured: dict = {}
    monkeypatch.setattr(os, "execve", lambda exe, argv, env: captured.update(argv=argv))
    cli_utils.reexec_with_mode(args, mode=mode)
    return list(captured["argv"])


def test_a_re_exec_from_an_embody_run_replays_the_device_and_grants(rosie, monkeypatch) -> None:
    args, _stop = cli._parsed_launch(["embody", "rosie"])
    argv = _reexec(monkeypatch, args, "sleep")
    assert argv[argv.index("--device") + 1] == "rosie" and "--require-media" in argv


def test_a_re_exec_replays_only_a_typed_llm(rosie, monkeypatch) -> None:
    """Delta review (Wire): an entry's launch.llm reaches the child as MAXIM_LLM_PROFILE, never as a typed flag the
    child would persist as the box-wide model."""
    home, _calls, _answers = rosie
    _write(home, SAVED)
    saved, _stop = cli._parsed_launch(["embody", "rosie"])
    assert "--language-model" not in _reexec(monkeypatch, saved, "live")
    typed, _stop = cli._parsed_launch(["embody", "rosie", "--llm", "gemma-7b-it"])
    argv = _reexec(monkeypatch, typed, "live")
    assert argv[argv.index("--language-model") + 1] == "gemma-7b-it"


def test_a_sleep_embody_run_wakes_into_a_strict_live_run(rosie, monkeypatch) -> None:
    """D30 (owner, 2026-12-11): an embody run is strict wherever it perceives, whatever mode it started in."""
    args, _stop = cli._parsed_launch(["embody", "rosie", "--mode", "sleep"])
    child = _build_parser().parse_args(_reexec(monkeypatch, args, "live")[3:])
    assert child.mode == "live" and child.require_media is True and child.device == "rosie"
    no_media, _stop = cli._parsed_launch(["embody", "rosie", "--mode", "sleep", "--no-media"])
    assert "--require-media" not in _reexec(monkeypatch, no_media, "live")


def test_embody_is_a_non_sim_subcommand_and_replayable_without_its_write() -> None:
    from maxim.utils.last_run import should_save

    assert "embody" in cli._NON_SIM_SUBCOMMANDS
    assert should_save(["embody", "rosie"]) and should_save(["embody", "rosie", "--dry-run"])
    assert not should_save(["embody", "rosie", "--mode", "live", "--save-defaults"])
    assert not should_save(["--robot-name", "embody"])  # a value, not the subcommand (delta review)


@pytest.mark.parametrize("persist", [True, False])
def test_normalize_args_persists_only_a_typed_llm(monkeypatch, persist) -> None:
    """Review S1: an entry's launch.llm must not become the box-wide model a later plain run auto-spawns."""
    from maxim.runtime import lane_backends

    written: list[str] = []
    monkeypatch.setattr(lane_backends, "_write_persisted_model", written.append)
    monkeypatch.delenv("MAXIM_LLM_PROFILE", raising=False)
    args = _build_parser().parse_args(["--llm", LOCAL_LLM])
    args._persist_language_model = persist
    cli_utils.normalize_args(args)
    assert written == ([LOCAL_LLM] if persist else [])
