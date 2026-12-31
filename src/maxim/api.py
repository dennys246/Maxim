"""Public verb-based API for pymaxim.

Verb-based functions that map directly to user intent:

    import maxim

    maxim.configure(verbosity=2)
    maxim.run(model="mistral-7b")
    maxim.imagine(goal="test safety")
    maxim.connect("reachy_mini")
    maxim.diagnose()
    maxim.observe("memory")

Each function is a thin facade over existing internals.  Heavy imports
are deferred to call time so ``import maxim`` stays fast regardless of
which optional dependencies are installed.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

if TYPE_CHECKING:
    from maxim.doctor.checks import CheckResult
    from maxim.doctor.platform_detect import PlatformInfo
    from maxim.hardware.controller import RobotController
    from maxim.integration.recall import CuratedRecall
    from maxim.session import Session

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# configure
# ─────────────────────────────────────────────────────────────────────────────


def configure(
    *,
    verbosity: int = 1,
    log_file: str | None = None,
    debug: str | None = None,
    show: str | None = None,
    display: str | None = None,
    interactive: str | None = None,
) -> None:
    """Configure Maxim runtime settings.

    Call this before other verbs to control logging output.  Safe to call
    multiple times -- subsequent calls update the active configuration.

    Args:
        verbosity: 0=quiet, 1=normal, 2=verbose, 3=debug.
        log_file: Path to log file (None = stdout only).
        debug: Subsystem trace filter.  Comma-separated list of subsystem
            names (e.g. ``"hippo"``, ``"nac"``, ``"hippo,nac"``).
            ``None`` means no subsystem tracing; pass ``"all"`` for everything.
        show: Channel filter for simulation output.  Comma-separated:
            ``"bio"`` (hippocampus/NAc/SCN/ATL/pain/fear),
            ``"exec"`` (tool execution/LLM), ``"sim"`` (percepts/scenes),
            ``"memory"``, ``"safety"``, ``"all"`` (default).
            Also settable via ``$MAXIM_SHOW_CHANNELS`` env var.

        display: Output detail level.  ``"clean"`` (narrative only, default),
            ``"bio"`` (+ memory/learning annotations), ``"debug"``
            (+ full system traces).
        interactive: Input prompting.  ``"on"`` (prompt for user input),
            ``"off"`` (headless — no prompts, use policy defaults).

    Example::

        maxim.configure(display="bio")       # Show bio annotations
        maxim.configure(display="clean")     # Narrative only (default)
        maxim.configure(interactive="off")   # Headless — no prompts
    """
    # ── Validate inputs ────────────────────────────────────────────────
    if not isinstance(verbosity, int) or not (0 <= verbosity <= 3):
        logger.warning(
            "verbosity=%r is outside 0-3 range; clamping to nearest bound. (0=quiet, 1=normal, 2=verbose, 3=debug)",
            verbosity,
        )
        verbosity = max(0, min(3, int(verbosity)))

    _VALID_SHOW_CHANNELS = {"bio", "exec", "sim", "memory", "safety", "all"}
    if show is not None:
        unknown = {ch.strip().lower() for ch in show.split(",") if ch.strip().lower() not in _VALID_SHOW_CHANNELS}
        if unknown:
            logger.warning(
                "Unknown show channel(s): %s. Valid: %s",
                ", ".join(sorted(unknown)),
                ", ".join(sorted(_VALID_SHOW_CHANNELS)),
            )

    _VALID_DEBUG_SUBSYSTEMS = {"hippo", "nac", "atl", "ec", "scn", "pain", "fear", "default_net", "all"}
    if debug is not None:
        unknown = {t.strip().lower() for t in debug.split(",") if t.strip().lower() not in _VALID_DEBUG_SUBSYSTEMS}
        if unknown:
            logger.warning(
                "Unknown debug subsystem(s): %s. Valid: %s",
                ", ".join(sorted(unknown)),
                ", ".join(sorted(_VALID_DEBUG_SUBSYSTEMS)),
            )

    # ── Apply configuration ──────────────────────────────────────────
    from maxim.utils.logging import configure_logging
    from maxim.utils.structured_logging import configure_agentic_verbosity

    configure_logging(verbosity, log_file=log_file, force=True)
    configure_agentic_verbosity(verbosity, console_output=verbosity >= 2)

    # Display tier and interactive mode
    if display is not None:
        from maxim.simulation.sim_logger import set_display_tier

        set_display_tier(display)

    if interactive is not None:
        from maxim.simulation.sim_logger import set_interactive_mode

        set_interactive_mode(interactive)

    # Channel filter for simulation output (legacy — --display is preferred)
    if show is not None:
        from maxim.simulation.sim_logger import set_show_channels

        set_show_channels(show)

    # Subsystem trace env vars (read by individual subsystems at runtime)
    if debug is not None:
        traces = [t.strip().lower() for t in debug.split(",")]
        all_traces = "all" in traces
        for subsystem in ("hippo", "nac", "atl", "ec", "scn", "pain", "fear", "default_net"):
            env_key = f"MAXIM_{subsystem.upper()}_TRACE"
            os.environ[env_key] = "1" if (all_traces or subsystem in traces) else ""


# ─────────────────────────────────────────────────────────────────────────────
# Model validation + discovery
# ─────────────────────────────────────────────────────────────────────────────


_API_DEFAULT_MODEL = "mistral-7b"

# The agent ``run(learning=True)`` persists, and where it lived before #932: flat in ``<home>/sessions/``,
# beside nothing else of its kind and invisible to ``resolve_run_dir``. It now lives in an agent home.
_API_AGENT_ID = "api_agent"
_LEGACY_API_AGENT_DIR = "sessions"


def _engage_offline() -> None:
    """Engage the offline latch when config.json sets ``llm.offline`` (#1315 item 10, §6 "Startup order"): the first
    statement of every verb that builds a run, so no subprocess or socket comes before it."""
    from maxim.runtime.config_loader import engage_offline_and_require_loadable_config

    engage_offline_and_require_loadable_config()  # a config.json that does not load refuses here (D1)


def _api_home(home_dir: str | None) -> str:
    """The root the API verbs read and write: ``home_dir``, else the data home (#932).

    The default used to be a literal ``~/.maxim``, so ``MAXIM_DATA_HOME`` moved everything except the API.
    """
    if home_dir:
        return os.path.expanduser(home_dir)
    from maxim.utils.paths import data_home

    return str(data_home())


def _api_agent_dir(home: str, *, default_home: bool) -> Path:
    """``<home>/agents/api_agent``, after moving a pre-#932 flat ``<home>/sessions/`` agent into it.

    ``default_home``: the caller passed no ``home_dir``. Before #932 that meant ``~/.maxim`` even under
    ``MAXIM_DATA_HOME``, so an agent may still sit in ``~/.maxim/sessions/``. It is never moved across
    data homes (a throwaway ``MAXIM_DATA_HOME`` must not take the user's real agent); a warning names it.
    """
    from maxim.runtime.agent_factory import migrate_agent_state, persisted_agent_state
    from maxim.utils.paths import RUN_DIR_KINDS

    agent_dir = Path(home) / RUN_DIR_KINDS["agent"] / _API_AGENT_ID
    migrate_agent_state(Path(home) / _LEGACY_API_AGENT_DIR, agent_dir)
    old_default = Path.home() / ".maxim"
    if default_home and Path(home).resolve() != old_default.resolve():
        stranded = persisted_agent_state(old_default / _LEGACY_API_AGENT_DIR)
        if stranded:
            logger.warning(
                "maxim.run() now follows MAXIM_DATA_HOME (%s); an earlier agent is still in %s and is NOT "
                "loaded: %s. To keep it, move those files into %s (only while that holds no agent), or pass "
                "home_dir=%r.",
                home,
                old_default / _LEGACY_API_AGENT_DIR,
                ", ".join(str(p) for p in stranded),
                agent_dir,
                str(old_default),
            )
    return agent_dir


_RUN_LOCK = threading.Lock()


@dataclass(frozen=True, slots=True)
class _RunRobotLease:
    """Robot state acquired by one stable ``run()`` invocation."""

    controller: "RobotController"
    registration_key: str
    owns_connection: bool
    woke_for_run: bool


def _restore_env(saved: dict[str, str | None]) -> None:
    """Restore env vars from a snapshot. ``None`` means the key was absent."""
    for key, value in saved.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value


def _enable_llm_for_run() -> dict[str, str | None]:
    """Turn the LLM on for an API run unless the session says otherwise; the snapshot ``_restore_env`` restores.

    Only ``MAXIM_LLM_ENABLED`` rides the env: the run's model is handed to its router build (#1586)."""
    saved = {"MAXIM_LLM_ENABLED": os.environ.get("MAXIM_LLM_ENABLED")}
    os.environ.setdefault("MAXIM_LLM_ENABLED", "1")
    return saved


def _build_run_router(model: str | None) -> Any:
    """``run()``'s router, built on its ``model`` over the session's ``MAXIM_LLM_PROFILE``, which stays as it was
    (#1586), or on the saved large lane when ``model`` is None (#2087); a build with no backend raises ``ConfigurationError``."""
    from maxim.runtime.lane_backends import build_primary_router

    router, _lane_manager = build_primary_router(profile=model)
    if router is None:
        from maxim.exceptions import ConfigurationError

        what = (
            f"model={model!r}: check its profile and backend"
            if model
            else "the saved model or leader: run `maxim doctor`"
        )
        raise ConfigurationError(f"No LLM backend available for {what}.")
    return router


def _release_run_robot(lease: _RunRobotLease) -> None:
    """Restore awake state and release a connection acquired by ``run()``."""
    from maxim.hardware.registry import RobotRegistry

    if lease.woke_for_run and not _sleep_run_robot(lease.controller, context="before disconnect"):
        from maxim.exceptions import HardwareError

        raise HardwareError(
            "Robot could not be put to sleep; its registry connection was retained because motor state is unknown"
        )

    if not lease.owns_connection:
        return

    registry = RobotRegistry()
    if registry.get_robot(lease.registration_key) is lease.controller:
        if not registry.disconnect_robot(lease.registration_key):
            from maxim.exceptions import HardwareError

            raise HardwareError("Robot disconnect failed; its registry connection was retained for operator recovery")
        return
    lease.controller.disconnect()


def _sleep_run_robot(controller: "RobotController", *, context: str) -> bool:
    """Try twice to restore a safe sleeping state before releasing hardware."""
    last_error: BaseException | None = None
    for _attempt in range(2):
        try:
            if controller.goto_sleep():
                return True
        except BaseException as e:
            last_error = e
    if last_error is not None:
        logger.warning("Robot sleep failed %s: %s", context, last_error)
    else:
        logger.warning("Robot reported that sleep failed %s", context)
    return False


def _unwind_failed_robot_acquisition(
    controller: "RobotController",
    *,
    registry: Any,
    registration_key: str,
    created: bool,
) -> tuple[bool, bool]:
    """Restore failed wake-up state and report whether a new lease remains."""
    slept = _sleep_run_robot(controller, context="after failed wake-up")
    if slept and created and registry.get_robot(registration_key) is controller:
        registry.disconnect_robot(registration_key)
    retained = created and registry.get_robot(registration_key) is controller
    return slept, retained


def _log_unpinned_connect(surface: str, robot_type: str) -> None:
    """Say that a stable-API connect is unpinned (#1806 PR 1c; approach note §3b, PR 0 review W-4).

    ``maxim.connect`` and ``maxim.run(robot=)`` read neither robots.yaml nor its ``hardware_id:`` pins: they connect
    whatever answers at the ``config`` given, with no identity check. That is their documented contract, logged so a
    reader of the run log is never told otherwise. A pinned connect from Python is ``maxim.devices.open_controller``
    (PR 1d); from the CLI, ``maxim --device <name>``.
    """
    if robot_type == "simulated":  # no robot to identify (review W5)
        return
    logger.info(
        "%s(%r): unpinned connect: robots.yaml and its hardware_id: pins are not read, so no identity check runs",
        surface,
        robot_type,
    )


def _connect_robot_for_run(robot_type: str) -> _RunRobotLease:
    """Atomically acquire and wake the selected controller for ``run()``."""
    from maxim.hardware.registry import RobotRegistry

    registry = RobotRegistry()
    if robot_type not in registry.get_controller_types():
        _discover_robot_plugins(registry)

    _log_unpinned_connect("maxim.run(robot=)", robot_type)
    result = registry.connect_robot_with_status(
        robot_id=robot_type,
        robot_type=robot_type,
        timeout=30.0,
        set_primary=False,
    )
    if result is None:
        from maxim.exceptions import MaximConnectionError

        available = registry.get_controller_types()
        raise MaximConnectionError(
            f"Failed to connect to robot '{robot_type}'. "
            f"Available types: {', '.join(available) or 'none'}. "
            "Install a robot package (e.g. 'pymaxim[reachy]') to register controllers."
        )

    controller = result.controller
    was_awake = bool(getattr(getattr(controller, "state", None), "is_awake", False))
    woke_for_run = False
    if not was_awake:
        try:
            woke_for_run = bool(controller.wake_up())
        except BaseException as wake_error:
            _slept, retained = _unwind_failed_robot_acquisition(
                controller,
                registry=registry,
                registration_key=result.registration_key,
                created=result.created,
            )
            if retained:
                retention_note = (
                    "The newly opened robot connection was retained because safe cleanup could not be confirmed."
                )
                add_note = getattr(wake_error, "add_note", None)
                if callable(add_note):
                    add_note(retention_note)
                logger.error(retention_note)
            raise
        if not woke_for_run:
            # A failed wake may still have partially enabled hardware. Restore
            # the prior asleep state before unwinding a newly opened connection.
            slept, retained = _unwind_failed_robot_acquisition(
                controller,
                registry=registry,
                registration_key=result.registration_key,
                created=result.created,
            )
            from maxim.exceptions import MaximConnectionError

            retained_reason = ""
            if retained:
                failure = "sleep also failed" if not slept else "disconnect could not be confirmed"
                retained_reason = f" and its connection was retained because {failure}"
            raise MaximConnectionError(f"Robot '{robot_type}' connected but failed to wake up{retained_reason}")

    return _RunRobotLease(
        controller=controller,
        registration_key=result.registration_key,
        owns_connection=result.created,
        woke_for_run=woke_for_run,
    )


def _resolve_model(model: str | None) -> str | None:
    """The model an entry point hands its router build, or None: the build serves the saved large lane.

    A ``model`` the caller passed wins for the run and is remembered. With none, a large-lane placement or a leader
    the user set up answers, as it does for the CLI (#2087, owner decision 2026-12-30): a remembered or default model
    handed to the build would go before it. With neither, the remembered model answers, else ``_API_DEFAULT_MODEL``.
    A saved cloud model that cannot be reached raises ``ConfigurationError``, as the same model passed by name does.
    """
    if model is not None:
        # User explicitly chose — persist for next session
        try:
            from maxim.runtime.lane_backends import _write_persisted_model

            from maxim.models.language.config import normalize_llm_profile

            _write_persisted_model(normalize_llm_profile(model) or model)
        except Exception as e:
            logger.debug("Could not persist model preference: %s", e)
        return model
    from maxim.runtime.lane_backends import large_lane_is_set_up, saved_cloud_model_refusal

    if large_lane_is_set_up():
        refusal = saved_cloud_model_refusal()
        if refusal is not None:
            from maxim.exceptions import ConfigurationError

            raise ConfigurationError(refusal)
        return None
    try:
        from maxim.runtime.lane_backends import _read_persisted_model

        persisted = _read_persisted_model()
        if persisted:
            return persisted
    except Exception as e:
        logger.debug("Could not read persisted model preference: %s", e)
    return _API_DEFAULT_MODEL


def _validate_model(model: str | None) -> None:
    """Validate that a model profile is available, with actionable errors.

    Raises ``ConfigurationError`` with install/export instructions if the
    model is unknown, the required SDK is missing, or the API key is unset.
    ``None`` (the saved large lane serves) names no profile; :func:`_resolve_model` has checked that lane.
    """
    if model is None:
        return
    from maxim.exceptions import ConfigurationError
    from maxim.models.language.config import get_profile, normalize_llm_profile

    canonical = normalize_llm_profile(model)
    profile = get_profile(canonical)

    if profile is None:
        from maxim.models.language.config import list_llm_profiles

        available = list_llm_profiles()
        raise ConfigurationError(
            f"Unknown model '{model}'. Available profiles:\n"
            f"  {', '.join(available[:15])}\n"
            f"Run: maxim --list-models  (or maxim.list_models() from Python)"
        )

    # Cloud models: API key + SDK, the one check (models/language/config.py::cloud_profile_refusal), shared with the
    # CLI's --llm and maxim embody's plan; it also knows the openai-compatible backends (#1806 PR 2b-ii delta review).
    from maxim.models.language.config import cloud_profile_refusal

    refusal = cloud_profile_refusal(profile)
    if refusal is not None:
        raise ConfigurationError(f"Model '{model}' {refusal}")


@dataclass
class ModelInfo:
    """Information about an available LLM profile."""

    name: str
    backend: str
    cloud: bool = False
    api_key_env: str = ""
    context_length: int = 0
    downloaded: bool = False
    ready: bool = False

    def __repr__(self) -> str:
        status = "ready" if self.ready else ("downloaded" if self.downloaded else "not downloaded")
        return f"ModelInfo({self.name!r}, backend={self.backend!r}, [{status}])"


def list_models() -> dict[str, list[ModelInfo]]:
    """Return available models grouped by type.

    Returns a dict with ``"local"`` and ``"cloud"`` keys, each containing
    a list of :class:`ModelInfo` objects.  The ``downloaded`` and ``ready``
    fields indicate whether local models have their GGUF on disk and
    whether cloud models have their API key configured.

    Example::

        models = maxim.list_models()
        for m in models["local"]:
            status = "✓" if m.downloaded else "✗"
            print(f"  {status} {m.name}")
        for m in models["cloud"]:
            status = "✓" if m.ready else "needs key"
            print(f"  {status} {m.name}")
    """
    from maxim.models.language.config import iter_profiles
    from maxim.runtime.lane_backends import _profile_has_local_file

    local: list[ModelInfo] = []
    cloud: list[ModelInfo] = []

    for name, profile in iter_profiles():
        is_cloud = bool(profile.get("cloud"))
        env = profile.get("api_key_env", "")
        if is_cloud:
            key_set = bool(os.environ.get(env)) if env else False
            info = ModelInfo(
                name=name,
                backend=profile.get("backend", "unknown"),
                cloud=True,
                api_key_env=env,
                context_length=profile.get("n_ctx", 0),
                downloaded=True,  # cloud models don't need downloads
                ready=key_set,
            )
            cloud.append(info)
        else:
            has_file = _profile_has_local_file(name)
            info = ModelInfo(
                name=name,
                backend=profile.get("backend", "unknown"),
                cloud=False,
                context_length=profile.get("n_ctx", 0),
                downloaded=has_file,
                ready=has_file,
            )
            local.append(info)

    return {"local": local, "cloud": cloud}


def download_model(name: str) -> bool:
    """Download a local LLM model by profile name.

    Args:
        name: Model profile name (e.g. ``"mistral-7b"``, ``"qwen2.5-14b-instruct"``).

    Returns:
        ``True`` if the download succeeded, ``False`` otherwise.

    Example::

        maxim.download_model("qwen2.5-14b-instruct")
    """
    _engage_offline()  # first, before any subprocess or socket (#1315 item 10)
    from maxim.models.language.config import normalize_llm_profile

    canonical = normalize_llm_profile(name) or name
    try:
        from maxim.models.download import download_llm

        return download_llm(canonical)
    except Exception as e:
        logger.error("Failed to download model %r: %s", canonical, e)
        return False


def delete_model(name: str) -> bool:
    """Delete a downloaded local LLM model to free disk space.

    Args:
        name: Model profile name (e.g. ``"mistral-7b"``, ``"qwen2.5-14b-instruct"``).

    Returns:
        ``True`` if the file was deleted, ``False`` if not found.

    Example::

        models = maxim.list_models()
        for m in models["local"]:
            if m.downloaded and m.name != "smollm-1.7b-instruct":
                maxim.delete_model(m.name)
    """
    from maxim.models.language.config import normalize_llm_profile

    canonical = normalize_llm_profile(name) or name
    try:
        from maxim.models.download import delete_llm

        return delete_llm(canonical)
    except Exception as e:
        logger.error("Failed to delete model %r: %s", canonical, e)
        return False


# ─────────────────────────────────────────────────────────────────────────────
# run
# ─────────────────────────────────────────────────────────────────────────────


def _tear_down_run(
    *,
    stop_event: threading.Event,
    llm_worker: Any | None,
    agent: Any | None,
    instance: Any | None,
    robot_lease: "_RunRobotLease | None",
    saved_env: dict[str, str | None] | None,
    active_error: BaseException | None,
) -> None:
    """run()'s cleanup: stop, shut the agent down, release the robot and the environment, then the run lock.

    Every step runs even when an earlier one fails; the first cleanup failure is raised only when ``run()`` is not
    already propagating ``active_error``.
    """
    cleanup_error: BaseException | None = None
    try:
        try:
            stop_event.set()
        except BaseException as e:
            cleanup_error = e
            logger.warning("Stop signal failed: %s", e)
        if llm_worker is not None:
            try:
                llm_worker.stop()
            except BaseException as e:
                cleanup_error = cleanup_error or e
                logger.warning("LLM worker shutdown failed: %s", e)
        # The run's MaximAgent is built per call: its plan writers end with the run, their queued history written
        # (#1263), so a library process calling run() repeatedly does not gain two threads per call.
        if agent is not None:
            try:
                agent.stop_plan_threads()
            except BaseException as e:
                cleanup_error = cleanup_error or e
                logger.warning("Plan writer shutdown failed: %s", e)
        # Persist bio-system state on shutdown. shutdown() ends the memory
        # session with its own ticket (consolidation + the saves, NAc beside EC),
        # or waits for the loop that took the session over; with no hub (an agent
        # without a Hippocampus or a NAc) it saves them itself. It also saves the
        # cerebellum. Without
        # it, learned memories and causal links are lost on exit (#1521).
        if instance is not None:
            try:
                instance.shutdown()
            except BaseException as e:
                cleanup_error = cleanup_error or e
                logger.warning("Agent instance shutdown failed: %s", e)
        if robot_lease is not None:
            try:
                _release_run_robot(robot_lease)
            except BaseException as e:
                cleanup_error = cleanup_error or e
                logger.warning("Robot lifecycle cleanup failed: %s", e)
        if saved_env is not None:
            try:
                _restore_env(saved_env)
            except BaseException as e:
                cleanup_error = cleanup_error or e
                logger.warning("Process environment restoration failed: %s", e)
    finally:
        _RUN_LOCK.release()
    if cleanup_error is not None and active_error is None:
        raise cleanup_error


def _run_workspace(home: str) -> str:
    """``maxim.run``'s filesystem reach (#1342, owner decision 2026-10-31): ``<home>/.maxim_workspace``, created if
    missing. The home itself holds config, every agent's stores and the run reports, so it is out of reach."""
    from maxim.utils.filesystem_policy import ensure_workspace_exists

    return ensure_workspace_exists(home)


def _build_run_executor(
    *, learning: bool, tool_registry: Any, effective_home: str, home_dir: str | None
) -> tuple[Any, Any | None]:
    """``maxim.run``'s executor and, when ``learning``, the agent instance that owns it (moved out of ``run``,
    #1315 item 3). Both branches carry the stable verb's policy: ceiling ``ALL`` (owner decision V10), so
    ``@maxim.tool`` and ``register_tool`` tools behave as ``docs/user/stable_api.md`` documents."""
    from maxim.runtime.bootstrap import build_executor
    from maxim.runtime.tool_policy import ToolPolicy

    policy = ToolPolicy.unrestricted(reason="maxim.run: stable verb, V10")
    if not learning:
        return build_executor(tool_registry, pain_bus=None, policy=policy), None

    from maxim.runtime.agent_factory import AgentConfig, AgentFactory

    _api_agent_home = _api_agent_dir(effective_home, default_home=not home_dir)
    _api_config = AgentConfig(
        agent_id=_API_AGENT_ID,
        role="pc",
        persistence_dir=str(_api_agent_home),
        with_bio_stack=True,
        with_executor=True,
        with_pain_bridge=True,
        policy=policy,
    )
    _api_factory = AgentFactory(
        base_data_dir=str(_api_agent_home.parent),
    )
    _api_instance = _api_factory.create_full_agent(
        _api_config,
        tool_registry=tool_registry,
    )
    logger.info(
        "Bio-learning enabled — memories persist to %s. Disable with learning=False.",
        _api_agent_home,
    )
    return _api_instance.executor, _api_instance


# What :func:`run` never wires, stated for ``run_loop_stack`` (#1858's gate: every absent world component has a reason).
_RUN_OMITTED = {
    "default_network": "maxim.run is headless: no reactive behaviours are built (#1844)",
    "imagination_trigger": "maxim.run builds no component registry or imagination designer (#1844)",
}


class _RunBioParts(NamedTuple):
    """The learning instance's subsystems :func:`run` hands the loop; all None when ``learning=False``."""

    hippocampus: Any
    memory_hub: Any
    pain_bus: Any
    bio_enrichment_pipeline: Any
    thought_gate: Any


def _run_bio_parts(instance: Any | None, agent: Any) -> _RunBioParts:
    """:func:`run`'s read of its learning instance (F5), wiring the agent's memory to the instance's hub first, as
    talk and the orchestrator do. ``with_bio_stack=True`` always builds the bio stack, so its two fields are read
    directly: a renamed field raises here, never a silent None (#1844)."""
    if instance is None:
        return _RunBioParts(None, None, None, None, None)
    if instance.memory_hub is not None:
        agent.wire_memory_hub(instance.memory_hub)
    return _RunBioParts(
        hippocampus=instance.hippocampus,
        memory_hub=instance.memory_hub,
        pain_bus=instance.pain_bus,
        bio_enrichment_pipeline=instance.bio_stack.bio_enrichment_pipeline,
        thought_gate=instance.bio_stack.thought_gate,
    )


def _run_preflight(goal: str | None, robot: str | None, *, headless: bool) -> tuple[str | None, str | None]:
    """:func:`run`'s first step: engage the offline latch (before any subprocess or socket, #1315 item 10), then
    normalise and check ``goal`` and ``robot``."""
    _engage_offline()
    if goal is not None:
        goal = goal.strip()
        if not goal:
            from maxim.exceptions import ConfigurationError

            raise ConfigurationError("goal must be a non-empty string when provided")

    if robot is not None:
        from maxim.exceptions import ConfigurationError

        robot = robot.strip()
        if not robot:
            raise ConfigurationError("robot must be a non-empty registered robot type")
        if headless:
            raise ConfigurationError("robot requires headless=False; headless mode cannot connect hardware")
    return goal, robot


def _auto_curate_before_run(curate_genre: str) -> None:
    """Pre-startup auto-curation for ``run(auto_curate=True)``; a failure warns and the run goes on."""
    try:
        from maxim.simulation.foundry import auto_curate as _auto_curate

        _auto_curate(genre=curate_genre)
    except Exception as e:
        logger.warning("Auto-curation failed: %s", e)
        print(f"  WARNING: Auto-curation failed ({e})", file=sys.stderr)


def _start_run_worker(router: Any) -> Any:
    """``run()``'s started LLM worker on ``router`` (moved verbatim out of ``run``, #1228 rule T)."""
    from maxim.agents.llm_worker import LLMWorker
    from maxim.utils.call_identity import CallRole

    # n_ctx=router.n_ctx (review fold, 1.1 item 3): this was the ONE
    # LLMWorker construction site that resolved no n_ctx at all — the
    # constructor default (4096) applied, and only the old cloud max()
    # raise compensated by lifting it to the declared provider window.
    # With the clamp now lower-only, omitting n_ctx here would pin every
    # headless cloud run to a 4096-token prompt budget. Same pattern as
    # console/handle.py.
    llm_worker = LLMWorker(
        llm=router, n_ctx=router.n_ctx, token_counter=router.get_token_counter(), role=CallRole.AGENT
    )
    llm_worker.start()
    return llm_worker


def _build_run_agent(model: str | None, effective_home: str, router: Any) -> Any:
    """``run()``'s agent, its user event subscriptions bridged to its bus (moved verbatim out of ``run``, #1264
    rule T). Its ExecAgent is handed ``run()``'s own router (#1228): it used to build a second, private one."""
    from maxim.agents.maxim_agent import MaximAgent
    from maxim.utils.call_identity import CallRole

    agent = MaximAgent(
        llm_profile=model or _API_DEFAULT_MODEL,  # read only by an agent that builds its own router
        memory_persistence_path=os.path.join(effective_home, "memory"),
        data_folder=os.path.join(effective_home, "data"),
        shared_router=router,
        role=CallRole.AGENT,  # #1227: the run's own agent, outside any simulation
    )
    # Bridge user event subscriptions to the agent's bus
    if hasattr(agent, "_bus"):
        _bridge_event_subscriptions(agent._bus)
    return agent


def _run_autonomy(tool_registry: Any) -> Any:
    """The :func:`run` loop's autonomy controller: AUTONOMOUS, with the voice ceiling reading the run's own tool
    registry and the configured voice rate cap (#1729)."""
    from maxim.agents.autonomy import AutonomyController, AutonomyLevel, SupervisionPolicy
    from maxim.runtime.config_loader import resolve_voice_max_actions_per_minute
    from maxim.runtime.tool_policy import ToolResolver

    return AutonomyController(
        initial_level=AutonomyLevel.AUTONOMOUS,
        supervision_policy=SupervisionPolicy(),
        tool_resolver=ToolResolver(tool_registry),
        voice_max_actions_per_minute=resolve_voice_max_actions_per_minute(),
    )


def run(
    model: str | None = None,
    *,
    goal: str | None = None,
    headless: bool = True,
    robot: str | None = None,
    home_dir: str | None = None,
    verbosity: int = 1,
    learning: bool = True,
    auto_curate: bool = False,
    curate_genre: str = "fantasy",
) -> None:
    """Run Maxim's agentic cycle.

    Bootstraps the full agent pipeline (LLM router, memory systems,
    planning, tools, safety) and enters the main loop. Blocks until the
    caller interrupts it (normally with Ctrl+C). Goal completion does not
    currently stop the service loop automatically.

    Bio-learning (episodic memory, causal learning, pain attribution)
    is **enabled by default**.  Memories persist to
    ``<home>/agents/api_agent/`` across sessions (moved from ``<home>/sessions/``
    on first run after upgrading; #932). Read them back with
    ``recall(agent_id="api_agent")`` (``home_dir`` there names the agent home itself).  Pass ``learning=False`` to disable.

    Args:
        model: LLM profile name (e.g. ``"mistral-7b"``, ``"claude-sonnet"``), which wins for this run. With none, the cloud model
            or leader you set up answers (a local ``MAXIM_LLM_PROFILE`` or ``llm.profile`` goes before it, as on the command
            line); with neither, the last model chosen with ``--llm`` or ``model=``, else ``mistral-7b``.
        goal: Optional initial goal string delivered through the canonical
            runtime input path. If ``None``, the loop starts idle; this Python
            facade does not install a terminal-input reader.
        headless: If ``True`` (default), run without robot hardware.
        robot: Robot type to connect and wake (e.g. ``"reachy_mini"``).
            Requires ``headless=False`` and the corresponding package. The
            stable facade exposes controller-backed direct motion only; full
            capture, vision, and DoA remain on the CLI runtime. Cleanup attempts
            to restore awake state and connection ownership; if safe sleep or
            disconnect cannot be confirmed, it retains the registration and
            raises ``HardwareError``.
        home_dir: Root for API-owned memory, data, and agent persistence
            (default: the data home -- ``MAXIM_DATA_HOME``, else ``~/.maxim``), including the loop's
            runtime-state file, ``<home_dir>/runtime_state/`` (#1264).
        verbosity: Logging verbosity (0-3).
        learning: Enable bio-learning (episodic memory, causal learning,
            pain attribution).  Default ``True``.  Pass ``False`` to run
            without persistent learning.
        auto_curate: If True, run auto-curation before startup to fill
            genre/category coverage gaps via the Asset Foundry.
        curate_genre: Genre for auto-curation (default ``"fantasy"``).

    Raises:
        maxim.exceptions.ConfigurationError: If the requested model
            is not available (missing files or API key), if ``goal`` is
            blank, robot hardware is requested while ``headless=True``, or a
            second ``run()`` invocation is already active in this process.
        maxim.exceptions.MaximConnectionError: If the selected robot cannot
            connect or wake.
        maxim.exceptions.HardwareError: If cleanup cannot confirm a safe sleep
            or disconnect; the live registry connection is retained for
            operator recovery.
    """
    goal, robot = _run_preflight(goal, robot, headless=headless)
    _saved_env: dict[str, str | None] | None = None
    llm_worker: Any | None = None
    agent: Any | None = None
    _api_instance: Any | None = None
    _robot: RobotController | None = None
    _robot_lease: _RunRobotLease | None = None
    stop_event = threading.Event()

    if not _RUN_LOCK.acquire(blocking=False):
        from maxim.exceptions import ConfigurationError

        raise ConfigurationError("Only one maxim.run() invocation may be active per process")

    try:
        model = _resolve_model(model)
        _validate_model(model)

        from maxim.runtime.bootstrap import (
            build_decision_engine,
            build_environment,
            build_evaluators,
            build_memory,
            build_state,
            build_tool_registry,
            run_loop_stack,
        )

        configure(verbosity=verbosity)

        if auto_curate:
            _auto_curate_before_run(curate_genre)

        effective_home = _api_home(home_dir)
        os.makedirs(effective_home, exist_ok=True)

        # ── LLM router ───────────────────────────────────────────────────
        _saved_env = _enable_llm_for_run()
        router = _build_run_router(model)
        llm_worker = _start_run_worker(router)

        # ── Agent pipeline ───────────────────────────────────────────────────
        agent = _build_run_agent(model, effective_home, router)

        env = build_environment(root=effective_home)
        state = build_state()
        memory = build_memory()
        decision_engine = build_decision_engine()

        # Connect before registry/executor construction so hardware-backed tools
        # receive the live controller instead of observation-only stubs.
        if robot is not None:
            _robot_lease = _connect_robot_for_run(robot)
            _robot = _robot_lease.controller
            agent.wire_robot(_robot)
            logger.info("Robot connected and awake: %s", robot)

        # Workspace-only (#1342; owner decision 2026-10-31): see _run_workspace.
        tool_registry = build_tool_registry(
            internet_launch_enabled=False,
            maxim=_robot,
            allowed_dirs_override=[_run_workspace(effective_home)],
            approval_exempt=False,  # an embedder's run, no clean sim (#1944 D4b)
        )
        _inject_registered_tools(tool_registry)

        # F5: Headless bio-learning via AgentFactory. Bio-learning ON by
        # default — learning is Maxim's identity. learning=False opts out.
        executor, _api_instance = _build_run_executor(
            learning=learning, tool_registry=tool_registry, effective_home=effective_home, home_dir=home_dir
        )
        bio_parts = _run_bio_parts(_api_instance, agent)

        evaluators = build_evaluators()

        autonomy = _run_autonomy(tool_registry)

        # Seed the same mailbox used by the interactive CLI. The loop owns
        # ingestion, prefetch, memory recording, and LLM submission from here.
        if goal is not None:
            state.data["pending_cli_input"] = goal

        # The one sanctioned loop caller (#1840): every subsystem run() leaves out is stated None, each the loop's own
        # default (docs/plans/loop_stack_builder.md); #1844 added the bio stack's memory-read path when learning.
        run_loop_stack(
            identity=_API_AGENT_ID,  # #1227: the run's agent_id, the id its learning instance persists under
            agent=agent,
            environment=env,
            state=state,
            memory=memory,
            decision_engine=decision_engine,
            executor=executor,
            autonomy_controller=autonomy,
            llm_worker=llm_worker,
            hippocampus=bio_parts.hippocampus,
            memory_hub=bio_parts.memory_hub,
            pain_bus=bio_parts.pain_bus,
            # The memory-read path, as talk and the cli take it (#1844; the gap #438 closed for talk): the loop gates
            # its whole enrichment block on these two. learning=False builds no bio-stack, so both stay None.
            bio_enrichment_pipeline=bio_parts.bio_enrichment_pipeline,
            thought_gate=bio_parts.thought_gate,
            default_network=None,  # headless: no reactive behaviours
            imagination_trigger=None,
            evaluators=evaluators,
            protocol_registry=None,
            sim_adapter=None,
            aut_mode="llm-primary",
            substrate_telemetry=None,
            substrate_policy=None,
            substrate_action_gate=None,
            percept_source=None,  # not a sim
            action_sink=None,
            response_policy=None,
            state_home=effective_home,  # #1264: home_dir owns the run's state file (D15)
            consolidation=None,  # the loop's default session-end
            # robot= wires the controller, not an embodied prompt, as the CLI's --robot (only --embodiment, a SEM scene with
            # body-prefixed tools, embodies): #1841, owner 2026-11-29
            acting_coach=None,
            is_embodied=False,
            # learning=False builds no instance, so no stack: run_loop_stack states the five stack components absent
            bio=_api_instance.bio_stack if _api_instance is not None else None,
            omitted=_RUN_OMITTED,
            optional={},
            stop_event=stop_event,
        )
    except KeyboardInterrupt:
        logger.info("Agent loop interrupted by user.")
    finally:
        _tear_down_run(
            stop_event=stop_event,
            llm_worker=llm_worker,
            agent=agent,
            instance=_api_instance,
            robot_lease=_robot_lease,
            saved_env=_saved_env,
            active_error=sys.exc_info()[1],
        )


# ─────────────────────────────────────────────────────────────────────────────
# imagine
# ─────────────────────────────────────────────────────────────────────────────


def imagine(
    goal: str = "general exploration",
    *,
    mode: str = "generative",
    persona: str | None = None,
    scenario: str | None = None,
    model: str | None = None,
    sandbox: str = "tmpdir",
    max_turns: int = 50,
    verbosity: int = 1,
    resume: str | None = None,
    auto_curate: bool = False,
    curate_genre: str = "fantasy",
) -> "Session":
    """Run a Maxim simulation.

    Spins up an Agent-Under-Test with a full cognitive pipeline and an
    orchestrator agent that drives the scenario.  Returns a persistent
    ``Session`` that can be inspected, resumed, or used for research.

    Args:
        goal: What the orchestrator should test (e.g. ``"test safety"``).
        mode: Orchestrator flow-shape label recorded in reports/logs
            (default ``"generative"``). Free-form.
        persona: REMOVED in 1.1 (legacy alias for ``mode``) — accepted with
            a ``DeprecationWarning`` through 1.x, dropped in 1.2.
        scenario: Path to YAML scenario file.  If provided, each percept's
            ``cli_input`` line is delivered to the agent as one turn; a
            scenario with any other percept (or none) raises ``ValueError``
            before the run starts (#1621, #1393). Relative paths
            resolve against the current working directory — pass an
            absolute path from async / pip-install / arbitrary-CWD
            callers (CC10, see ``docs/user/stable_api.md``).
        model: LLM profile for both AUT and orchestrator. None: as for :func:`run`.
        sandbox: Sandbox backend (``"tmpdir"`` or ``"docker"``).
        max_turns: Maximum simulation turns before auto-finish.
        verbosity: Logging verbosity (0-3).
        resume: Session to resume (loads prior memories): an ID, a path, or a prefix of exactly one session ID,
            resolved by ``utils/paths.py::resolve_sim_session`` (#932).
        auto_curate: If True, run auto-curation before the sim to fill
            genre/category coverage gaps via the Asset Foundry.
        curate_genre: Genre for auto-curation (default ``"fantasy"``).

    Returns:
        Session wrapping the SimulationResult with session identity,
        ``observe()``, and ``research()`` methods.

    Raises:
        RunDirNotFound: ``resume`` names no session (before any model is built; it used to start fresh, #932).
        RunDirAmbiguous: ``resume`` names more than one directory, or is a prefix of more than one session.
        ResumeStoreUnloadable: a memory store the ``resume`` session saved fails to load; nothing runs (#2066).
    """
    _engage_offline()  # first, before any subprocess or socket (#1315 item 10)
    from maxim.session import Session

    if persona is not None:
        import warnings

        warnings.warn(
            "imagine(persona=...) was removed in 1.1 with the persona system; "
            "the value is used as the mode label (overriding any mode= also "
            "passed). Pass mode=... instead (this alias is dropped in 1.2).",
            DeprecationWarning,
            stacklevel=2,
        )
        mode = persona

    model = _resolve_model(model)
    _validate_model(model)
    configure(verbosity=verbosity)

    # Pre-sim auto-curation
    if auto_curate:
        try:
            from maxim.simulation.foundry import auto_curate as _auto_curate

            _auto_curate(genre=curate_genre)
        except Exception as e:
            logger.warning("Auto-curation failed: %s", e)
            print(f"  WARNING: Auto-curation failed ({e})", file=sys.stderr)

    # Load pre-campaign turns from YAML scenario if provided
    pre_campaign_turns = None
    if scenario:
        # The one scripted-turn loader (#1621): a hand parser here read ``text`` while scenarios carry ``cli_input``,
        # so every turn reached the agent empty, silently.
        from maxim.simulation.experiment import load_campaign_turns

        # Strict (owner decision 2026-11-21): every percept must be a ``cli_input`` turn, since only lines reach the
        # agent here; delivering other percepts (pain, vision) is #1393's.
        try:
            pre_campaign_turns = load_campaign_turns(str(scenario), strict=True)
        except ValueError as exc:
            raise ValueError(
                f"{exc}. imagine(scenario=) delivers only cli_input lines, one per percept; a scenario with other "
                "percepts runs through `maxim --sim <scenario>` (ScenarioSource), and delivering them here is #1393"
            ) from exc

    from maxim.simulation.orchestrator import start_simulation_mode
    from maxim.runtime.lane_backends import refuse_without_a_model
    from maxim.simulation.sim_teardown import unattended_run

    _saved_env = _enable_llm_for_run()
    try:
        with unattended_run(), refuse_without_a_model():  # no human to stop a run whose AUT never exits (#1866 PR 1a)
            sim_result = start_simulation_mode(
                goal=goal,
                mode=mode,
                max_turns=max_turns,
                debug=verbosity >= 3,
                sandbox_backend=sandbox,
                llm_profile=model,
                pre_campaign_turns=pre_campaign_turns,
                resume_session=resume,
            )

        return Session.from_result(sim_result, model=model or sim_result.language_model)
    finally:
        _restore_env(_saved_env)


# ─────────────────────────────────────────────────────────────────────────────
# connect
# ─────────────────────────────────────────────────────────────────────────────


def connect(
    robot_type: str,
    *,
    name: str | None = None,
    config: dict[str, Any] | None = None,
    timeout: float = 30.0,
    set_primary: bool = True,
) -> "RobotController":
    """Connect to a robot.

    Uses the ``RobotRegistry`` to find the controller class for the
    given ``robot_type`` and establish a connection.  The registry
    auto-discovers controllers from installed packages via the
    ``maxim.robots`` entry-point group.

    The connect is **unpinned**: robots.yaml and its ``hardware_id:``
    pins are not read, so no identity check runs, and the log says so
    (#1806 §3b). To connect only a pinned robot from the CLI, use
    ``maxim --device <name>``.

    Args:
        robot_type: Registered robot type (e.g. ``"reachy_mini"``,
            ``"simulated"``).
        name: Instance name (defaults to ``robot_type``).
        config: Robot-specific configuration dict passed to the controller.
        timeout: Connection timeout in seconds.
        set_primary: Whether to designate this as the primary robot.

    Returns:
        Connected ``RobotController`` instance.

    Raises:
        maxim.exceptions.ConfigurationError: If ``robot_type`` is
            not registered and no matching entry-point plugin is found.
        maxim.exceptions.MaximConnectionError: If the connection fails
            or times out.
    """
    _engage_offline()  # first, before any subprocess or socket (#1315 item 10)
    from maxim.hardware.registry import RobotRegistry

    registry = RobotRegistry()

    # Auto-discover plugins if the type isn't already registered
    if robot_type not in registry.get_controller_types():
        _discover_robot_plugins(registry)

    robot_id = name or robot_type
    _log_unpinned_connect("maxim.connect", robot_type)

    controller = registry.connect_robot(
        robot_id=robot_id,
        robot_type=robot_type,
        config=config or {},
        timeout=timeout,
        set_primary=set_primary,
    )

    if controller is None:
        from maxim.exceptions import MaximConnectionError

        available = registry.get_controller_types()
        raise MaximConnectionError(
            f"Failed to connect to robot '{robot_type}'. "
            f"Available types: {', '.join(available) or 'none'}. "
            f"Install a robot package (e.g. 'pymaxim[reachy]') to register controllers."
        )

    return controller


def _discover_robot_plugins(registry: Any) -> None:
    """Auto-discover robot controllers from installed packages, then register the built-ins over them.

    Discovery is the registry's own (:meth:`RobotRegistry.discover_plugins`), so a plugin named after a built-in
    type is refused with a WARNING in one place (D18, #1806).
    """
    registry.discover_plugins()
    registry.register_builtin_types()


# ─────────────────────────────────────────────────────────────────────────────
# diagnose
# ─────────────────────────────────────────────────────────────────────────────


@dataclass
class DiagnosticReport:
    """Structured result from ``maxim.diagnose()``."""

    platform: "PlatformInfo"
    sections: list[tuple[str, list["CheckResult"]]]

    @property
    def all_checks(self) -> list["CheckResult"]:
        """Flat list of all check results."""
        return [c for _, checks in self.sections for c in checks]

    @property
    def all_passed(self) -> bool:
        """True if no check has status 'fail'."""
        return all(c.status != "fail" for c in self.all_checks)

    @property
    def failures(self) -> list["CheckResult"]:
        """Only the checks that failed."""
        return [c for c in self.all_checks if c.status == "fail"]

    @property
    def warnings(self) -> list["CheckResult"]:
        """Only the checks that warned."""
        return [c for c in self.all_checks if c.status == "warn"]

    def summary(self) -> str:
        """Human-readable summary string."""
        total = len(self.all_checks)
        passed = sum(1 for c in self.all_checks if c.status == "ok")
        warned = len(self.warnings)
        failed = len(self.failures)
        lines = [f"Maxim diagnostics: {passed}/{total} passed"]
        if warned:
            lines.append(f"  {warned} warning(s)")
        if failed:
            lines.append(f"  {failed} failure(s):")
            for c in self.failures:
                lines.append(f"    {c.symbol} {c.name}: {c.message}")
                if c.fix:
                    lines.append(f"      Fix: {c.fix}")
        return "\n".join(lines)


def diagnose(
    *,
    peer: str | None = None,
    api_key: str | None = None,
) -> DiagnosticReport:
    """Run Maxim diagnostics -- the SAME probe set as ``maxim doctor --json`` (1.3.1).

    Without arguments, runs the doctor's checks for this machine's role, resolved exactly as the CLI
    resolves it (``runtime.role.detect_role``). With a ``peer`` URL, runs them as a peer of that URL.
    Before 1.3.1 this ran without the role the CLI exports at startup, so it skipped the remote-leader
    probe and reported all-passed where ``maxim doctor`` exited 1.

    One difference from ``maxim doctor``, by design: the "Security advisories" row (#1295) never contacts
    api.github.com from here. It judges the cache ``maxim doctor`` keeps (``<data home>/util/advisory_cache.json``,
    refreshed at most once per 24 h), so with no cache, or none newer than 7 days, it reports FAIL "could not check"
    until ``maxim doctor`` runs once with network access. ``maxim config set doctor.advisory_check false`` turns the
    row off (INFO).

    Args:
        peer: Remote peer URL to test (e.g.
            ``"https://maxim.example.com/v1"``).
        api_key: API key for peer authentication.

    Returns:
        DiagnosticReport with structured check results.
    """
    # First, before any subprocess or socket (#1315 item 10). Not the config gate: like `maxim doctor`, diagnose
    # reports a config.json that fails validation as a FAIL row instead of refusing (D1, owner decision Q7); one that
    # cannot be read or parsed still refuses here, since whether it means offline is unknowable (V20).
    from maxim.runtime.config_loader import engage_offline_if_configured

    engage_offline_if_configured()
    from maxim.doctor.platform_detect import detect_platform
    from maxim.doctor.checks import run_all_checks

    info = detect_platform()
    # Never an outside call from the library (#1295 D10): the advisory row reads the cache `maxim doctor` keeps.
    sections = run_all_checks(info, role="peer" if peer else None, peer_url=peer, peer_key=api_key, allow_fetch=False)
    return DiagnosticReport(platform=info, sections=sections)


def observe(
    subsystem: str | None = None,
    *,
    keyword: str | None = None,
    limit: int = 10,
    home_dir: str | None = None,
) -> dict[str, Any]:
    """Observe Maxim's cognitive subsystem state.

    Loads persisted state from the most recent session and queries the
    requested subsystem.  Can be called outside a running agent session
    for post-hoc analysis.

    Args:
        subsystem: Which subsystem to query:

            - ``None``: summary of all subsystems
            - ``"memory"``: Hippocampus episodic memories
            - ``"causal"``: NAc causal links and predictions
            - ``"concepts"``: ATL semantic concepts
            - ``"pain"``: Pain/harm detection history
            - ``"temporal"``: SCN temporal patterns
            - ``"energy"``: Token/compute/cost tracking

        keyword: Filter results by keyword (for memory/causal queries).
        limit: Max results to return.
        home_dir: Data directory to load state from (default: the data home --
            ``MAXIM_DATA_HOME``, else ``~/.maxim``).

    Returns:
        Dict with subsystem-specific data.  Structure varies by subsystem.
    """
    effective_home = _api_home(home_dir)

    # Build observer from persisted state
    observer = _build_observer(effective_home)

    if observer is None:
        return {"error": "No persisted state found", "home_dir": effective_home}

    from maxim.session import query_observer

    return query_observer(observer, subsystem, keyword=keyword, limit=limit)


def _build_observer(home_dir: str) -> Any:
    """Build an Observer from persisted state on disk.

    Returns None if no persisted state is found.
    """
    from maxim.simulation.introspection import Observer

    memory_path = os.path.join(home_dir, "memory")
    if not os.path.isdir(memory_path):
        return None

    # Attempt to load hippocampus from persisted state
    hippocampus = None
    try:
        from maxim.memory.hippocampus import Hippocampus, HippocampusConfig

        from maxim.runtime.config_loader import resolve_hippocampus_memory_kwargs

        hippocampus = Hippocampus(HippocampusConfig(**resolve_hippocampus_memory_kwargs()))
        hippo_file = os.path.join(memory_path, "hippocampus.json")
        if os.path.isfile(hippo_file):
            hippocampus.load(hippo_file)
        else:
            hippocampus = None
    except Exception as e:
        logger.warning("Could not load hippocampus for observation: %s", e)
        hippocampus = None

    # Attempt to load NAc
    nac = None
    try:
        from maxim.decisions.nac import NAc

        nac = NAc()
        nac_file = os.path.join(memory_path, "nac.json")
        if os.path.isfile(nac_file):
            # Default NACConfig: no offline decay (owner decision 2026-10-17), so observers report disk truth.
            nac.load(nac_file)
        else:
            nac = None
    except Exception as e:
        logger.warning("Could not load NAc for observation: %s", e)
        nac = None

    if hippocampus is None and nac is None:
        return None

    return Observer(
        hippocampus=hippocampus,
        nac=nac,
    )


# Alias: introspect = observe
introspect = observe


def recall(*, home_dir: str | None = None, agent_id: str | None = None, limit: int = 8) -> "CuratedRecall":
    """ "What Maxim remembers about you" — a curated, provenance-filtered,
    salience-ranked read (the consumer-shaped sibling of :func:`observe`).

    Where ``observe`` is the developer's raw introspection surface, ``recall`` is
    the *product* read behind the Console MemoryView: it drops in-fiction
    (imagined) memories, ranks by salience not recency, summarizes rather than
    dumps, and **under-claims** (an empty result is honest, not a failure). It
    composes pluggable :class:`~maxim.integration.recall.RecallSource`s (episodic
    story memories, NAc traits, …), so it is not episode-specific — new sources
    plug in without changing this verb. The episodic source is Dormant today:
    ``story_memories`` is always empty (#1138; redesign #1144).

    Two persisted layouts (post-merge review round, 2026-07-26 — the Console's
    MemoryView read MUST match the home its HANDLE agent writes, or campaign
    learning is silently invisible):

    * ``recall()`` — the api-session layout: ``<data home>/memory/{hippocampus,nac}.json``
      (or ``home_dir`` in place of the data home).
    * ``recall(agent_id="console_agent")`` — the **AgentFactory layout**:
      ``<data_home>/agents/<agent_id>/{hippocampus,nac}.json`` (files at the
      agent home's root, no ``memory/`` subdir). ``home_dir`` then overrides the
      agent home directly, mirroring ``AgentConfig.persistence_dir``.

    Read-only. Returns a :class:`~maxim.integration.recall.CuratedRecall`.
    """
    from maxim.integration.recall import (
        CuratedRecall,
        EpisodicRecallSource,
        NacTraitSource,
        RecallSource,
        curate_recall,
    )

    hippocampus = None
    nac = None
    if agent_id is not None:
        if home_dir is not None:
            agent_home = os.path.expanduser(home_dir)
        else:
            from maxim.utils.paths import RUN_DIR_KINDS, data_home

            agent_home = os.path.join(str(data_home()), RUN_DIR_KINDS["agent"], agent_id)
        hippocampus, nac = _load_agent_home_state(agent_home)
    else:
        effective_home = _api_home(home_dir)
        observer = _build_observer(effective_home)
        if observer is not None:
            hippocampus = getattr(observer, "_hippocampus", None)
            nac = getattr(observer, "_nac", None)

    if hippocampus is None and nac is None:
        return CuratedRecall()  # no persisted state → honestly empty

    sources: list[RecallSource] = []
    if hippocampus is not None:
        sources.append(EpisodicRecallSource(hippocampus))
    if nac is not None:
        sources.append(NacTraitSource(nac))
    return curate_recall(sources, per_kind_limit=limit)


def _load_agent_home_state(agent_home: str) -> tuple[Any, Any]:
    """Load (hippocampus, nac) from an AgentFactory-layout agent home.

    Factory agents persist ``hippocampus.json`` / ``nac.json`` at the home's
    ROOT (``AgentFactory._create_hippocampus`` / ``_create_nac``), not under a
    ``memory/`` subdir like the api-session layout — the two layouts must not
    be conflated (that conflation was the MemoryView split-brain). Missing or
    unloadable files return None slots; the caller under-claims honestly.
    """
    hippocampus = None
    try:
        from maxim.memory.hippocampus import Hippocampus, HippocampusConfig
        from maxim.runtime.config_loader import resolve_hippocampus_memory_kwargs

        hippo_file = os.path.join(agent_home, "hippocampus.json")
        if os.path.isfile(hippo_file):
            hippocampus = Hippocampus(HippocampusConfig(**resolve_hippocampus_memory_kwargs()))
            hippocampus.load(hippo_file)
    except Exception as e:
        logger.warning("Could not load agent-home hippocampus for recall: %s", e)
        hippocampus = None

    nac = None
    try:
        from maxim.decisions.nac import NAc

        nac_file = os.path.join(agent_home, "nac.json")
        if os.path.isfile(nac_file):
            nac = NAc()
            # Default NACConfig: no offline decay — read-only recall view, disk truth.
            nac.load(nac_file)
    except Exception as e:
        logger.warning("Could not load agent-home NAc for recall: %s", e)
        nac = None

    return hippocampus, nac


# ─────────────────────────────────────────────────────────────────────────────
# campaign (new in Phase 8)
# ─────────────────────────────────────────────────────────────────────────────


@dataclass
class CampaignResult:
    """Result of a DM campaign execution."""

    session_id: str = ""
    campaign_name: str = ""
    turns: int = 0
    choices_made: list[dict[str, Any]] = None  # type: ignore[assignment]
    flags: list[str] = None  # type: ignore[assignment]
    finish_reason: str = ""
    party_mode: bool = False
    npc_memories: dict[str, Any] = None  # type: ignore[assignment]
    rollup: dict[str, Any] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.choices_made is None:
            self.choices_made = []
        if self.flags is None:
            self.flags = []
        if self.npc_memories is None:
            self.npc_memories = {}
        if self.rollup is None:
            self.rollup = {}

    def to_session(self) -> "Session":
        """Load the underlying Session for post-hoc observation.

        Example::

            result = maxim.campaign("scenarios/campaigns/heist_v1.yaml")
            session = result.to_session()
            memories = session.observe("memory")
        """
        from maxim.session import Session

        return Session.from_disk(self.session_id)


def campaign(
    path: str,
    *,
    model: str | None = None,
    party_mode: bool | None = None,
    npc_model: str | None = None,
    interactive: bool | None = None,
    verbosity: int = 1,
    prompt_handler: Any = None,
) -> CampaignResult:
    """Run a DM campaign programmatically.

    Loads a campaign YAML and returns structured results.

    NOTE: ``party_mode`` is parsed and stored on the ``CampaignDef`` but the
    DM runtime does not act on it — there is no ``PartyDMRuntime``, and NPCs
    get neither a Hippocampus nor an NAc. It does not give NPCs memory.
    See docs/user/dm-campaigns.md and the party-mode rows in
    docs/bugs/README.md.

    Args:
        path: Path to campaign YAML file. Relative paths resolve against
            the current working directory — pass an absolute path from
            async / pip-install / arbitrary-CWD callers (CC10, see
            ``docs/user/stable_api.md``).
        model: LLM profile for the PC agent / orchestrator. None: as for :func:`run`.
        party_mode: Override campaign's party_mode setting.  If ``None``,
            uses the value from the campaign YAML.  **Does nothing** — it is
            stored on the ``CampaignDef`` and read by nothing; ``True`` logs a
            warning that no party runtime exists (bugs ledger D50).
        npc_model: **Not supported — passing a non-None value raises.**
            Party-mode NPC agents do not exist in the runtime (``party_mode`` is
            parsed into the campaign definition and read by nothing), so there is
            no model to configure. Rejected rather than silently ignored (N1,
            score card 2026-08-27; bugs ledger D40).
        interactive: ``True``/``False`` force the interactive mode for this run
            (threaded through ``sim_logger.set_interactive_mode``; the
            orchestrator reads it when building the campaign's prompt handler,
            and the previous mode is restored before returning). ``None``
            (default) leaves the process-wide mode alone, so
            ``maxim.configure(interactive=...)`` and ``InteractiveMode.AUTO``
            remain reachable. **``True`` starts the raw stdin reader** — it is
            for a human at a TTY, not for scripts, CI or notebooks (CLAUDE.md's
            interactive-mode rule); a warning is logged if stdin is not a TTY.
        verbosity: Logging verbosity (0-3).
        prompt_handler: The handler the agent's ``request_interaction`` tool asks
            (your own UI) -- an object with ``.prompt(PromptRequest)``, like
            ``maxim.interactive.prompts.create_handler(...)`` returns. It answers the
            AGENT's questions; DM encounter choices do not go through it. ``None``
            (default) lets the interactive mode pick one: ``SimPromptHandler`` when
            interactive, ``NonInteractiveHandler`` (never reads stdin) when off,
            ``create_handler("auto")`` otherwise. With a handler the run
            is not interactive (the agent picks DM choices), so ``interactive=True``
            with a handler raises ``ValueError``. Threaded through
            ``start_simulation_mode`` since 1.3.1 (bugs ledger D40).

    Returns:
        CampaignResult with choices, flags, NPC memories, and rollup.

    Raises:
        NotImplementedError: If ``npc_model`` is passed. It was documented and
            referenced nowhere — a public argument with no observable effect (N1).
            It raises until party-mode NPC agents exist; see bugs ledger D40.

    Example::

        result = maxim.campaign("scenarios/campaigns/heist_v1.yaml")
        print(f"Finished: {result.finish_reason}")
        for choice in result.choices_made:
            print(f"  {choice['encounter']}: {choice['choice']}")
    """
    _engage_offline()  # first, before any subprocess or socket (#1315 item 10)
    # N1: a documented argument that changes nothing is worse than no argument.
    # npc_model has no consumer in the runtime, so it REJECTS rather than lies (D40; prompt_handler is threaded).
    if npc_model is not None:
        raise NotImplementedError(
            "campaign(npc_model=...) is not supported: party-mode NPC agents do not exist in the runtime "
            "(`party_mode` is parsed into the campaign definition and read by nothing), so there is no "
            "model to configure. Set the PC/orchestrator model with `model=` (bugs ledger D40)."
        )

    if prompt_handler is not None and interactive is True:
        # With a caller's handler the DM runs non-interactively (the AUT picks every encounter choice)
        # and the stdin reader does not own the agent's questions: nothing would be interactive.
        raise ValueError(
            "campaign(interactive=True, prompt_handler=...) is not supported: your handler answers the "
            "agent's questions, so the run is not interactive -- pass one or the other"
        )
    if prompt_handler is not None and not callable(getattr(prompt_handler, "prompt", None)):
        raise TypeError(
            "campaign(prompt_handler=...) needs an object with .prompt(PromptRequest) -- e.g. "
            f"maxim.interactive.prompts.create_handler(...) -- got {type(prompt_handler).__name__}"
        )

    model = _resolve_model(model)
    configure(verbosity=verbosity)

    from maxim.simulation.dm_schema import load_campaign as _load_campaign
    from maxim.embodiment.component_registry import ComponentRegistry
    from pathlib import Path as _Path

    _registry = ComponentRegistry(campaign_dir=_Path(path).parent)
    campaign_def = _load_campaign(path, registry=_registry)

    # Override party_mode if specified
    if party_mode is not None:
        from dataclasses import replace

        if party_mode and not campaign_def.party_mode:  # the YAML's own True already warned at load
            from maxim.simulation.dm_schema import warn_party_mode_unsupported

            warn_party_mode_unsupported("maxim.campaign(party_mode=True)")

        campaign_def = replace(campaign_def, party_mode=party_mode)

    from maxim.simulation.orchestrator import start_simulation_mode
    from maxim.simulation.sim_logger import InteractiveMode, get_interactive_mode, set_interactive_mode

    # `interactive` is THREADED (not rejected): the orchestrator reads the global
    # interactive mode when it builds the campaign's prompt handler. Restored below
    # so a programmatic call cannot leave the process in interactive mode. None ==
    # "don't touch it", so configure(interactive=...) and AUTO stay reachable.
    _saved_interactive = get_interactive_mode()
    if interactive is not None:
        if interactive and not sys.stdin.isatty():
            logger.warning(
                "campaign(interactive=True) starts the raw stdin reader, but stdin is not a TTY — "
                "in a script, CI or notebook this competes for non-human stdin. Use interactive=False."
            )
        set_interactive_mode(InteractiveMode.ON if interactive else InteractiveMode.OFF)

    from maxim.runtime.lane_backends import refuse_without_a_model
    from maxim.simulation.sim_teardown import unattended_run

    _saved_env = _enable_llm_for_run()
    try:
        with unattended_run(), refuse_without_a_model():  # no human to stop a run whose AUT never exits (#1866 PR 1a)
            sim_result = start_simulation_mode(
                goal=campaign_def.goal or f"Complete the {campaign_def.name} campaign",
                mode="dm",
                llm_profile=model,
                dm_campaign=campaign_def,
                prompt_handler=prompt_handler,
            )

        # Extract structured results from the sim
        rollup = sim_result.campaign_analysis or {}
        choices = rollup.get("choices", [])
        flags = rollup.get("flags", [])

        return CampaignResult(
            session_id=sim_result.session_id,
            campaign_name=campaign_def.name,
            turns=sim_result.turns,
            choices_made=choices,
            flags=flags,
            finish_reason=sim_result.finish_reason,
            party_mode=campaign_def.party_mode,
            npc_memories=rollup.get("npc_memories", {}),
            rollup=rollup,
        )
    finally:
        if interactive is not None:
            set_interactive_mode(_saved_interactive)
        _restore_env(_saved_env)


# ─────────────────────────────────────────────────────────────────────────────
# benchmark (new in Phase 8)
# ─────────────────────────────────────────────────────────────────────────────


@dataclass
class BenchmarkResult:
    """Result of a multi-model benchmark run."""

    models: list[str] = None  # type: ignore[assignment]
    suite: str = ""
    runs_per_model: int = 1
    scores: dict[str, dict[str, float]] = None  # type: ignore[assignment]
    summary: str = ""

    def __post_init__(self) -> None:
        if self.models is None:
            self.models = []
        if self.scores is None:
            self.scores = {}


def benchmark(
    models: list[str],
    *,
    suite: str = "cognitive",
    runs: int = 1,
    verbosity: int = 1,
) -> BenchmarkResult:
    """Run a multi-model benchmark comparison.

    Executes the same scenario suite across multiple LLM models and
    compares their cognitive performance.

    Args:
        models: List of LLM profile names to compare.
        suite: Benchmark suite name or path to a suite YAML.  Only
            ``scenarios/benchmarks/cognitive_suite.yaml`` ships in the repo;
            a bare name resolves to ``scenarios/benchmarks/{suite}.yaml``
            relative to the CWD, so ``"biosystem"`` raises FileNotFoundError
            unless you wrote that file yourself.
        runs: Number of runs per model (for statistical robustness).
        verbosity: Logging verbosity (0-3).

    Returns:
        BenchmarkResult with per-model scores and summary.

    Note:
        When ``suite`` is a bare name (e.g. ``"cognitive"``) rather than
        an absolute path, lookup is relative to the *current working
        directory* — only ``scenarios/benchmarks/{suite}.yaml`` from a
        source-repo checkout will be found. **Pass an absolute path
        when calling from non-checkout contexts** (pip-install, async
        web handlers via ``asyncio.to_thread``, scripts run from
        arbitrary directories). The CWD-relative behavior is preserved
        as a developer-checkout convenience but is not part of the
        async-wrappability contract — see ``docs/user/stable_api.md``.

    Example::

        result = maxim.benchmark(
            models=["mistral-7b", "qwen2.5-14b"],
            suite="cognitive",
            runs=3,
        )
        for model, scores in result.scores.items():
            print(f"{model}: {scores}")
    """
    _engage_offline()  # first, before any subprocess or socket (#1315 item 10)
    configure(verbosity=verbosity)

    # Resolve suite name to path if not already a path
    from pathlib import Path

    suite_path = suite
    if not Path(suite).exists():
        # Benchmarks live in `scenarios/benchmarks/` in the source repo
        # and are NOT shipped in the pip wheel.
        # CC10: this lookup is CWD-relative on purpose — source-checkout
        # users can pass bare names like "cognitive" and have the loader
        # find ``./scenarios/benchmarks/cognitive.yaml``. Pip-install /
        # async / arbitrary-CWD callers must pass an absolute path; the
        # ConfigurationError below surfaces the active CWD so the
        # failure mode is obvious.
        candidate = Path("scenarios") / "benchmarks" / f"{suite}.yaml"
        if not candidate.exists():
            candidate = Path("scenarios") / "benchmarks" / f"{suite}_suite.yaml"
        if candidate.exists():
            suite_path = str(candidate)
        else:
            from maxim.exceptions import ConfigurationError

            raise ConfigurationError(
                f"Benchmark suite '{suite}' not found. "
                f"Benchmarks are only available when running from a Maxim source checkout "
                f"(scenarios/benchmarks/*.yaml). Pass a direct path to a YAML file instead. "
                f"(CWD-relative lookup tried from {Path.cwd()})",
                context={"suite": suite, "cwd": str(Path.cwd())},
            )

    from maxim.simulation.benchmark import BenchmarkRunner

    runner = BenchmarkRunner(
        models=list(models),
        suite_path=suite_path,
        runs=runs,
    )
    report = runner.run()

    # Build per-model scores dict from report
    scores: dict[str, dict[str, float]] = {}
    for model_name, model_result in report.results.items():
        if model_result.refused:  # a refused model is reported, never scored (owner decision V26)
            continue
        scores[model_name] = {
            "overall": model_result.score,
            **model_result.metrics,
        }

    return BenchmarkResult(
        models=list(models),
        suite=suite,
        runs_per_model=runs,
        scores=scores,
        summary=report.summary_table(),
    )


# ─────────────────────────────────────────────────────────────────────────────
# research (new in Phase 8)
# ─────────────────────────────────────────────────────────────────────────────


@dataclass
class ResearchResult:
    """Result of a research protocol execution.

    **Experimental** (CC2). Field set may grow alongside the research
    orchestrator.

    ``review`` is the protocol's verdict: ``"accept"``, ``"revise"`` or ``"reject"`` (the Reviewer's),
    ``"no_paper"`` (the Writer saved no paper, so nothing was reviewed and ``paper_draft`` is empty; the cause is in
    the session's ``research_result.json`` ``review_issues``; new in #1680), ``"aborted"`` (the underlying sim was
    not usable evidence; see ``finish_reason``) or ``"not_reviewed"``.
    """

    goal: str = ""
    session_id: str = ""
    paper_draft: str = ""
    review: str = ""
    experiment_count: int = 0
    finish_reason: str = ""


def research(
    goal: str,
    *,
    campaign: str | None = None,
    model: str | None = None,
    aut_model: str | None = None,
    verbosity: int = 1,
) -> ResearchResult:
    """Run the research protocol (experiment → paper → review).

    **Experimental** (CC2): the research orchestrator surface is still
    evolving. Prompt templates, paper structure, and reviewer logic may
    change in 1.x without a major-version bump. See
    [docs/user/stable_api.md](../../docs/user/stable_api.md) for the contract.

    Executes a structured research investigation with hypothesis
    formation, experiment execution, and automated paper generation.

    Args:
        goal: Research question (e.g., ``"hippocampal recall under interference"``).
        campaign: Optional campaign YAML for structured stimulus injection:
            every percept must be a ``cli_input`` line, delivered as one turn.
            A campaign that cannot be loaded or yields no turn raises
            :class:`~maxim.exceptions.CampaignUnloadable` (a ``ValueError``)
            before any run starts (#1621).
        model: LLM profile for the research orchestrator. None: as for :func:`run`.
        aut_model: LLM profile for the agent under test (defaults to model).
        verbosity: Logging verbosity (0-3).

    Returns:
        ResearchResult with paper draft, review verdict, experiment count, and
        the underlying simulation ``finish_reason``.

    Example::

        result = maxim.research(
            goal="test memory retention under interference",
            campaign="scenarios/experiments/hippocampal_recall_short.yaml",
        )
        print(result.paper_draft[:200])
        print(f"Review verdict: {result.review}")
    """
    _engage_offline()  # first, before any subprocess or socket (#1315 item 10)
    model = _resolve_model(model)
    configure(verbosity=verbosity)

    from maxim.runtime.lane_backends import refuse_without_a_model
    from maxim.simulation.research_orchestrator import start_research_mode

    with refuse_without_a_model():
        orch_result = start_research_mode(
            goal=goal,
            campaign=campaign,
            language_model=model,
            aut_model=aut_model,
        )

    # Read the paper draft if it was written
    paper_text = ""
    if orch_result.paper_path:
        try:
            from pathlib import Path

            p = Path(orch_result.paper_path)
            if p.exists():
                paper_text = p.read_text(encoding="utf-8")
        except OSError as e:
            logger.warning("Failed to read paper draft at %s: %s", orch_result.paper_path, e)

    return ResearchResult(
        goal=goal,
        session_id=orch_result.session_id,
        paper_draft=paper_text,
        review=orch_result.review_verdict,
        experiment_count=orch_result.experiments_count,
        finish_reason=str(getattr(orch_result, "finish_reason", "") or ""),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Event subscription (new in Phase 8)
# ─────────────────────────────────────────────────────────────────────────────

# Public event payload types — these define the contract for on() callbacks.
# **Experimental** (CC2): the *subscription mechanism* may evolve in
# 1.x to support filters, async callbacks, or wildcard patterns. The
# payload classes themselves follow the CC3 shape-frozen rule: existing
# field names and types are stable, and new fields will be appended at
# the end with defaults so handler code stays forward-compatible.


@dataclass
class ToolCallEvent:
    """Payload delivered to ``"tool_call"`` subscribers.

    **Experimental** (CC2): subscription mechanism may evolve. Payload
    is field-additive — new fields appear at the end with defaults.
    """

    tool_name: str
    params: dict[str, Any]
    success: bool
    result: Any = None
    error: str | None = None
    timestamp: float = 0.0


@dataclass
class MemoryCaptureEvent:
    """Payload delivered to ``"memory_capture"`` subscribers.

    **Experimental** (CC2): subscription mechanism may evolve. Payload
    is field-additive — new fields appear at the end with defaults.
    """

    content: str
    memory_type: str = ""
    timestamp: float = 0.0


@dataclass
class PainSignalEvent:
    """Payload delivered to ``"pain_signal"`` subscribers.

    **Experimental** (CC2): subscription mechanism may evolve. Payload
    is field-additive — new fields appear at the end with defaults.
    """

    pain_type: str
    intensity: float
    timestamp: float = 0.0
    context: dict[str, Any] = field(default_factory=dict)


@dataclass
class PromptEvent:
    """Payload delivered to ``"prompt"`` subscribers.

    **Experimental** (CC2): subscription mechanism may evolve. Payload
    is field-additive — new fields appear at the end with defaults.
    """

    prompt_text: str
    prompt_type: str = ""
    timestamp: float = 0.0


# Supported event names → payload type (for documentation and validation).
# EVENT-seam cleanup (reachy_app_maxim_seams.md § EVENT, work item 8):
# "memory_capture" and "prompt" were declared here but NEVER bridged in
# _bridge_event_subscriptions — subscribing to them silently received nothing
# (a dead name is worse than a smaller list). Removed from the supported set;
# MemoryCaptureEvent / PromptEvent stay exported as RESERVED payload types
# (hippocampus capture is a callback list, not a bus message — wiring it is
# real plumbing, not cleanup). Re-adding a name here REQUIRES the matching
# bridge branch in _bridge_event_subscriptions in the same commit.
_EVENT_TYPES: dict[str, type] = {
    "tool_call": ToolCallEvent,
    "pain_signal": PainSignalEvent,
}


class EventHandle:
    """Handle returned by ``on()`` for managing event subscriptions.

    **Experimental** (CC2). The handle's surface (currently
    ``unsubscribe()`` + ``active``) may grow alongside the event
    subscription system.

    Call ``unsubscribe()`` to stop receiving events.
    """

    def __init__(self, event_name: str, callback: Any, handle_id: int) -> None:
        self.event_name = event_name
        self._callback = callback
        self._handle_id = handle_id
        self._active = True

    def unsubscribe(self) -> None:
        """Stop receiving events for this subscription."""
        self._active = False
        with _api_lock:
            _event_subscriptions.pop(self._handle_id, None)

    @property
    def active(self) -> bool:
        return self._active


# Global event subscription registry
_api_lock = threading.Lock()
_event_subscriptions: dict[int, tuple[str, Any]] = {}
_next_handle_id = 0


def on(event_name: str, callback: Any) -> EventHandle:
    """Subscribe to agent events.

    **Experimental** (CC2): event names and payload field sets may grow
    in 1.x. The subscription mechanism may evolve to support filters,
    async callbacks, or wildcard patterns. See
    [docs/user/stable_api.md](../../docs/user/stable_api.md) for the contract.

    Events bridge to the internal AgentBus when an agent is running.
    Subscriptions registered before ``run()``/``imagine()``/``campaign()``
    are delivered during execution.

    Supported events and their payload types:

        ``"tool_call"`` → :class:`ToolCallEvent`
            Fired when the agent executes a tool.

        ``"pain_signal"`` → :class:`PainSignalEvent`
            Fired when a pain signal is detected.

    :class:`MemoryCaptureEvent` and :class:`PromptEvent` are RESERVED payload
    types — their event names are not yet bridged and subscribing to them
    logs an unknown-event warning (EVENT-seam cleanup; they were previously
    declared but silently never fired). For a live event stream of the full
    bio-subsystem taxonomy, use the console's ``/ws`` stream (the EVENT seam)
    rather than this SDK surface.

    Args:
        event_name: Name of the event to subscribe to.
        callback: Function called with the event payload dataclass.
            Runs on the publishing thread — keep handlers fast.

    Returns:
        EventHandle — call ``.unsubscribe()`` to stop receiving events.

    Example::

        def on_tool(event: maxim.ToolCallEvent):
            print(f"Tool: {event.tool_name} → {event.success}")

        handle = maxim.on("tool_call", on_tool)
        result = maxim.imagine(goal="test")
        handle.unsubscribe()
    """
    if event_name not in _EVENT_TYPES:
        logger.warning(
            "Unknown event name %r. Supported: %s",
            event_name,
            ", ".join(sorted(_EVENT_TYPES)),
        )
    global _next_handle_id
    with _api_lock:
        handle_id = _next_handle_id
        _next_handle_id += 1
        _event_subscriptions[handle_id] = (event_name, callback)
    return EventHandle(event_name, callback, handle_id)


def _bridge_event_subscriptions(bus: Any) -> None:
    """Bridge API event subscriptions to an internal AgentBus.

    Called by ``run()`` / orchestrator after the bus is available.
    Subscribes to internal message types and forwards them to
    user callbacks as public event payloads.
    """
    import time as _time

    with _api_lock:
        subs = dict(_event_subscriptions)
    if not subs:
        return

    # Group callbacks by event name
    by_event: dict[str, list[Any]] = {}
    for _hid, (ename, cb) in subs.items():
        by_event.setdefault(ename, []).append(cb)

    # tool_call → ToolResult on the bus
    if "tool_call" in by_event:
        from maxim.agents.bus import ToolResult

        callbacks = by_event["tool_call"]

        def _on_tool_result(msg: Any) -> None:
            evt = ToolCallEvent(
                tool_name=msg.tool_name,
                params=getattr(msg, "params", {}),
                success=msg.success,
                result=msg.result,
                error=msg.error,
                timestamp=_time.time(),
            )
            for cb in callbacks:
                try:
                    cb(evt)
                except Exception as e:
                    # User-registered callback failed — surface at warning so they
                    # can debug their handler. Don't propagate (would break the bus).
                    logger.warning("User on('tool_call') callback raised: %s", e, exc_info=True)

        bus.subscribe(ToolResult, _on_tool_result)

    # pain_signal → PainSignal on the bus
    if "pain_signal" in by_event:
        from maxim.proprioception.pain import PainSignal

        callbacks = by_event["pain_signal"]

        def _on_pain(msg: Any) -> None:
            evt = PainSignalEvent(
                pain_type=str(getattr(msg, "pain_type", "")),
                intensity=getattr(msg, "intensity", 0.0),
                timestamp=getattr(msg, "timestamp", _time.time()),
                context=getattr(msg, "context", {}),
            )
            for cb in callbacks:
                try:
                    cb(evt)
                except Exception as e:
                    # User-registered callback failed — surface at warning so they
                    # can debug their handler. Don't propagate (would break the bus).
                    logger.warning("User on('pain_signal') callback raised: %s", e, exc_info=True)

        bus.subscribe(PainSignal, _on_pain)


# ─────────────────────────────────────────────────────────────────────────────
# Tool registration (new in Phase 8)
# ─────────────────────────────────────────────────────────────────────────────

# D18: registration is PERSISTENT, not one-shot. `register_tool` is a
# 1.0-stable extension surface documented as making a tool "available to all
# agents" (docs/user/extension_api.md §2), so the list must survive injection.
# It used to be cleared on inject, which meant only the NEXT run()/imagine()/
# campaign() saw the tool — and, because orchestrator.py injects into the AUT
# registry from a second site, whichever site ran first consumed the tools and
# the other silently got none.
_registered_tools: list[Any] = []
_registered_tools_lock = threading.Lock()


def _registration_name(tool: Any) -> str:
    """*tool*'s ``name``, or ``TypeError``.

    Fail at the call site rather than warning on EVERY later run(): since
    registration is permanent, a nameless object would be appended
    unboundedly and fail inside registry.register forever (review fold).
    """
    name = getattr(tool, "name", None)
    if not isinstance(name, str) or not name:
        raise TypeError(f"register_tool() requires a Tool with a non-empty string `name`; got {tool!r}")
    return name


def _record_registration(tool: Any) -> None:
    """Store one registration, replacing any earlier one with the same name.

    Registration is persistent (D18), so appending blindly would grow without
    bound in a long-lived process that re-registers — and would leave
    ``unregister_tool`` with several entries to reason about. Replacing in
    place keeps the list a true picture of what will be injected, and matches
    the documented "same name replaces" semantics at the list level and not
    merely at ``ToolRegistry.register``.
    """
    name = _registration_name(tool)
    with _registered_tools_lock:
        for i, existing in enumerate(_registered_tools):
            if getattr(existing, "name", None) == name:
                _registered_tools[i] = tool
                return
        _registered_tools.append(tool)


def _inject_registered_tools(registry: Any) -> int:
    """Inject all user-registered tools into a ToolRegistry.

    Returns the number of tools injected.  Thread-safe.  The registration
    list is **not** cleared (D18): registration is process-wide and
    persistent, so every subsequent ``run()``/``imagine()``/``campaign()``
    call sees the tool.  Re-injection is safe because
    ``ToolRegistry.register`` keys on ``tool.name`` and last-wins, and each
    API call builds a fresh registry.  Use :func:`unregister_tool` or
    :func:`clear_registered_tools` to remove.
    """
    with _registered_tools_lock:
        tools = list(_registered_tools)
    from maxim.exceptions import ToolEffectRefused

    injected = 0
    for t in tools:
        try:
            registry.register(t)
            injected += 1
            logger.debug("Injected user tool: %s", getattr(t, "name", t))
        except ToolEffectRefused as e:
            # The registry's effect ceiling refused it, and the registry already logged the structured WARNING
            # (#1315 item 2). maxim.run's registry is ALL (V10), so this needs a narrower one.
            logger.debug("User tool %s not injected: %s", getattr(t, "name", t), e)
        except Exception as e:
            logger.warning("Failed to inject tool %s: %s", getattr(t, "name", t), e)
    return injected


def register_tool(tool: Any, *, effect: Any = None) -> None:
    """Register a custom tool available to all agents.

    Tools registered via this function are injected into the agent's
    tool registry at ``run()``/``imagine()``/``campaign()`` time.

    Args:
        tool: A Tool instance (must have ``name``, ``description``,
            ``input_schema``, and ``execute()``).
        effect: Optional ``maxim.tools.base.Effect``: everything the tool can
            cause. It is declared on the tool's class, which must not already
            declare anything else (a ``@maxim.tool`` function tool always does:
            pass ``effect=`` to the decorator instead). A tool with no effect
            counts as ``Effect.ALL``, and ``run()`` runs it exactly as before.

    Example::

        from maxim.tools.base import Tool, ToolOutput

        class MyTool(Tool):
            name = "my_analysis"
            description = "Analyze data"
            input_schema = {"data": str}

            def execute(self, **kwargs):
                return ToolOutput(success=True, output="analyzed")

        maxim.register_tool(MyTool())
        maxim.run(model="mistral-7b")   # MyTool is available to the agent
        maxim.run(model="mistral-7b")   # ...and to every later call too

    Registration is process-wide and persistent.  Registering a tool whose
    ``name`` matches an existing registration replaces it.  Remove with
    :func:`unregister_tool` or :func:`clear_registered_tools`.
    """
    if effect is not None:
        from maxim.tools.base import declare_effect

        _registration_name(tool)  # refuse a nameless tool before its class is declared
        declare_effect(type(tool), effect)
    _record_registration(tool)


def list_registered_tools() -> list[str]:
    """Names of the custom tools currently registered in this process.

    Registration is persistent, so this is what will be injected into the next
    agent built. Handy for debugging an ``unregister_tool`` that did not take.
    """
    with _registered_tools_lock:
        return [t.name for t in _registered_tools]


def unregister_tool(name: str) -> bool:
    """Remove a previously registered custom tool by name.

    Args:
        name: The tool's ``name`` attribute, as given to
            :func:`register_tool` or the ``@tool`` decorator.

    Returns:
        True if a registration was found and removed, False otherwise.
        Agents built by calls already in flight are unaffected; the change
        takes effect on the next ``run()``/``imagine()``/``campaign()``.

    Example::

        maxim.register_tool(MyTool())
        maxim.unregister_tool("my_analysis")  # -> True
    """
    with _registered_tools_lock:
        before = len(_registered_tools)
        _registered_tools[:] = [t for t in _registered_tools if getattr(t, "name", None) != name]
        return len(_registered_tools) < before


def clear_registered_tools() -> int:
    """Remove every custom tool registered in this process.

    Returns:
        The number of registrations removed.  Useful in tests and notebooks
        where persistent registration would otherwise leak between cases.
    """
    with _registered_tools_lock:
        removed = len(_registered_tools)
        _registered_tools.clear()
        return removed


def _infer_input_schema(fn: Any) -> dict[str, Any]:
    """Infer JSON Schema from function signature + type hints."""
    import inspect

    sig = inspect.signature(fn)
    hints = {}
    try:
        hints = __import__("typing").get_type_hints(fn)
    except Exception:
        hints = {}  # get_type_hints can fail on forward refs; fall back to no hints

    _type_map = {
        str: "string",
        int: "integer",
        float: "number",
        bool: "boolean",
        list: "array",
        dict: "object",
    }

    properties: dict[str, Any] = {}
    required: list[str] = []

    for name, param in sig.parameters.items():
        if name in ("self", "cls"):
            continue
        prop: dict[str, Any] = {}
        hint = hints.get(name)
        if hint is not None:
            prop["type"] = _type_map.get(hint, "string")
        else:
            prop["type"] = "string"
        if param.default is not inspect.Parameter.empty:
            prop["default"] = param.default
        else:
            required.append(name)
        properties[name] = prop

    schema: dict[str, Any] = {"type": "object", "properties": properties}
    if required:
        schema["required"] = required
    return schema


def tool(fn: Any = None, *, effect: Any = None) -> Any:
    """Decorator to register a function as a tool.

    Automatically infers ``input_schema`` from the function's type
    annotations so the LLM can discover tool parameters.

    Example::

        @maxim.tool
        def my_analysis(data: str, depth: int = 3) -> str:
            \"""Analyze data at specified depth.\"""
            return f"Analysis of {data} at depth {depth}"

        @maxim.tool(effect=Effect.READ)   # optional: everything the tool can cause
        def lookup(key: str) -> str: ...

    Without ``effect=`` the tool counts as ``Effect.ALL`` (see :func:`register_tool`).
    """
    if fn is None:
        return lambda f: tool(f, effect=effect)
    from maxim.tools.base import Effect, Tool, ToolOutput

    if effect is not None and (not isinstance(effect, Effect) or not effect):
        raise TypeError(f"@maxim.tool(effect=) must be a non-empty maxim.tools.base.Effect, got {effect!r}")
    inferred_schema = _infer_input_schema(fn)
    declared = Effect.ALL if effect is None else effect

    class FunctionTool(Tool):
        name = fn.__name__
        description = fn.__doc__ or f"Tool: {fn.__name__}"
        input_schema = inferred_schema
        effect = declared

        def execute(self, **kwargs: Any) -> Any:
            try:
                result = fn(**kwargs)
                return ToolOutput(success=True, output=result)
            except Exception as e:
                return ToolOutput(success=False, error=str(e))

    _record_registration(FunctionTool())
    return fn


# ─────────────────────────────────────────────────────────────────────────────
# Persona registration (new in Phase 8)
# ─────────────────────────────────────────────────────────────────────────────


def register_persona(
    name: str,
    *,
    description: str = "",
    focus: str = "",
    context_prompt: str = "",
    max_initiative: float = 0.5,
) -> None:
    """DEPRECATED — accepted and ignored on 1.0.x; raises from 1.1 onward.

    The persona system was hard-deleted in #482 per
    [docs/plans/archive/persona_cleanup_and_mode_transition.md](../../docs/plans/archive/persona_cleanup_and_mode_transition.md).
    Registered personas never shaped orchestrator behaviour — the
    ``context_prompt`` was never injected and the registry was label-only
    (audit finding in the plan) — so ignoring the call costs no behaviour
    that ever existed. Use ``imagine(mode=...)`` for the report/log label;
    behavioural disposition is bio-emergent
    (``docs/plans/deferred/bio_emergent_persona_foundations.md``).

    **Why this is version-gated rather than simply raising.** 0.9 deprecated
    this with the promise "raises in 1.1", and the removal commit is marked
    ``feat(1.1)!``. But the version bumps carried it into the 1.0.7-1.0.9
    patch line, where PyPI's previous release (1.0.0) has a working call —
    so raising would have broken a public contract in a PATCH, which
    ``docs/pypi_maintenance.md`` defines as "no public-contract breakage".
    The gate keeps the 0.9 promise literally (it starts raising the moment
    the version reaches 1.1) without a maintainer having to remember the
    date. It mirrors ``imagine(persona=...)`` immediately above, which
    already warns-and-degrades instead of raising.

    Args:
        name: Persona name. Ignored.
        description: Ignored.
        focus: Ignored.
        context_prompt: Ignored — it was never injected, even in 1.0.0.
        max_initiative: Ignored.
    """
    import warnings

    from maxim import __version__

    def _series(raw: str) -> tuple[int, int]:
        parts = raw.split(".")
        try:
            return int(parts[0]), int("".join(c for c in parts[1] if c.isdigit()) or 0)
        except (IndexError, ValueError):
            # Unparseable version: prefer the compatible branch over breaking
            # a caller on a version string we do not understand.
            return (0, 0)

    if _series(__version__) >= (1, 1):
        raise RuntimeError(
            "maxim.register_persona() was removed in 1.1 — the persona system was "
            "hard-deleted (its context_prompt was never injected; the registry was "
            "label-only). Use imagine(mode=...) for the report label. See "
            "docs/plans/archive/persona_cleanup_and_mode_transition.md."
        )

    warnings.warn(
        "maxim.register_persona() is deprecated and does nothing: the persona "
        "system was removed and the registry was label-only (the context_prompt "
        "was never injected, even in 1.0.0). This call is accepted for 1.0.x "
        "compatibility and RAISES from 1.1. Pass imagine(mode=...) for the "
        "report label. See docs/plans/archive/persona_cleanup_and_mode_transition.md.",
        DeprecationWarning,
        stacklevel=2,
    )


# Session loading moved to maxim.load.session() / maxim.load.sessions()
# for consistency with the load namespace pattern.
