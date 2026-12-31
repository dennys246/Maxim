"""Per-lane LLM backend construction (multi-LLM Phase 3 + 4).

LaneBackendManager creates and caches one backend per WorkerPool lane, driven
by the lane's LaneConfig. Backends are loaded lazily on first access.

Safety gates (env-driven, all defaulted to safe values):
- MAXIM_MAX_CONCURRENT_BACKENDS (default 2) — hard cap on cached backends,
  refusing to create more when exceeded. Protects VRAM/RAM.
- MAXIM_MAX_CLOUD_LANES (default 0) — hard cap on lanes using cloud endpoints.
  Zero by default forces users to opt in; the session cost ceiling in
  LLMRouter provides a second layer.

Remote/cloud classification:
- remote_url with private-IP / localhost host → "self-hosted" (no cloud gate)
- remote_url with public host → "cloud" (gated by MAXIM_MAX_CLOUD_LANES
  AND the existing LLMRouter cloud_enabled flag)
"""

from __future__ import annotations

import dataclasses
import logging
import os
import socket
import threading
import time
from pathlib import Path
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Literal
from urllib.parse import urlparse

from maxim.models.language.types import RESOLVED_KEY_MARKER

logger = logging.getLogger(__name__)

from maxim import _offline
from maxim.runtime.config_loader import PRIMARY_LANE_TIER, SERVED_LANE_TIERS
from maxim.runtime.worker_pool import LaneConfig, Origin, ProviderPlacement

# ─── Plan 3 R2.5: backend-class dispatch table ─────────────────────────
#
# Maps a short string identifier to a lazy import path for the backend
# class that will serve a remote-URL lane. ``_build_remote_backend``
# writes the selected identifier into the provider config's ``type``
# field, and ``LLMRouter._get_backend_for_provider`` imports +
# instantiates the corresponding class via
# :func:`resolve_backend_class` at call time.
#
# **R3 review fix:** the original R2.5 shipped this as an identity map
# (``{"openai": "openai", "maxim_peer": "maxim_peer"}``) with
# ``_get_backend_for_provider`` hard-coding the ``"maxim_peer"`` /
# ``"maxim-peer"`` branch as a string literal. That meant the dispatch
# table provided zero indirection — adding a new backend required edits
# in two places, and a typo in either would silently fall through to
# the router's "unknown provider" warn. The table is now authoritative:
# the router imports ``resolve_backend_class`` and dispatches through
# it, so adding a new backend is exactly one change here.
#
# Values are ``(module_path, class_name)`` tuples rather than class
# objects so optional-dependency backends (e.g., Anthropic SDK, future
# Google Gemini peers) don't pay an import cost on every startup.
BACKEND_CLASSES: dict[str, tuple[str, str]] = {
    "openai": ("maxim.models.language.openai_backend", "_OpenAIBackend"),
    "maxim_peer": ("maxim.models.language.maxim_peer_backend", "_MaximPeerBackend"),
}


def resolve_backend_class(identifier: str) -> type | None:
    """Lazy-import the backend class for a ``BACKEND_CLASSES`` identifier.

    Accepts the canonical ``"maxim_peer"`` spelling plus the
    hyphenated variant ``"maxim-peer"`` so operator-written configs
    that use either spelling resolve to the same class. Returns
    ``None`` if the identifier is unknown or the import fails — the
    router then treats it as an unclassified provider type and emits a
    warning.
    """
    canonical = identifier.strip().lower().replace("-", "_")
    entry = BACKEND_CLASSES.get(canonical)
    if entry is None:
        return None
    module_path, class_name = entry
    try:
        module = __import__(module_path, fromlist=[class_name])
        cls = getattr(module, class_name, None)
    except Exception:  # pragma: no cover — optional dep missing
        return None
    if not isinstance(cls, type):
        return None
    return cls


def _classify_backend(kind: str) -> str:
    """Pick a backend identifier for a classified lane.

    ``kind`` is the output of :meth:`LaneBackendManager._classify` —
    ``"self-hosted"`` or ``"cloud"``. Self-hosted lanes get the Plan 3
    ``_MaximPeerBackend`` (single HTTP call, typed failure, no internal
    repeat); cloud lanes keep the existing ``_OpenAIBackend`` with its
    full retry + cost tracking + PII redaction shape.
    """
    if kind == "self-hosted":
        return "maxim_peer"
    return "openai"


def _safe_int_env(name: str, default: int) -> int:
    """Parse an integer env var, returning *default* on invalid input."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except (ValueError, TypeError):
        logger.warning("Invalid %s=%r, using default %d", name, raw, default)
        return default


def _safe_float_env(
    name: str,
    default: float,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
) -> float:
    """Parse a float env var with optional clamping. Falls back on bad input.

    Used by P6's probe-tuning knobs (``MAXIM_REMOTE_PROBE_*``) where a
    typo or out-of-range value should fall back to the documented default
    instead of, say, a 0-second timeout that bricks every probe.
    """
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        value = float(raw)
    except (ValueError, TypeError):
        logger.warning("Invalid %s=%r, using default %s", name, raw, default)
        return default
    if value != value:  # "nan" parses but passes every bound check: invalid input (D9, B2 #1352)
        logger.warning("Invalid %s=%r, using default %s", name, raw, default)
        return default
    if min_value is not None and value < min_value:
        return min_value
    if max_value is not None and value > max_value:
        return max_value
    return value


# ─── Pre-upgrade tier snapshot (peer_leader_flexibility_plan F0.3) ──────
#
# Frozen snapshot of `_INFER_VRAM_TIERS` as of the commit that introduced
# the pinning-migration logic. `_maybe_pin_pre_upgrade_profile` used it to
# compute what an existing leader would have picked before the tier table
# expanded, and pinned it to that choice (dormant since 2026-12-30: below).
#
# When `_INFER_VRAM_TIERS` changes (e.g., P4a adds a qwen2.5-14b row),
# THIS snapshot stays frozen. That's the whole point of the migration
# safety: the pinning decision is made against the OLD table, not
# whatever the new table says.
#
# DO NOT update this table when adding new profiles to
# `_INFER_VRAM_TIERS`. This is a historical record.
#
# Dormant since 2026-12-30, with the pin (see `_maybe_pin_pre_upgrade_profile`): nothing reads it.
_PRE_P4A_INFER_VRAM_TIERS: tuple[tuple[float, str], ...] = (
    (14.0, "llama-2-13b-chat"),
    (8.0, "llama-3-8b-instruct"),
    (4.0, "mistral-7b-instruct-v0.2"),
    (0.0, "smollm-1.7b-instruct"),
)


def _pick_pre_upgrade_infer_profile(vram_gb: float) -> str:
    """Walk the frozen pre-P4a tier table for a given VRAM budget. Dormant since 2026-12-30, with the pin.

    Returns the profile a pre-P4a leader would have picked for its
    large/infer tier. The pinning migration used it; dormant, unread.
    """
    for min_vram, profile in _PRE_P4A_INFER_VRAM_TIERS:
        if vram_gb >= min_vram:
            return profile
    return _PRE_P4A_INFER_VRAM_TIERS[-1][1]


def classify_self_hosted_lane(remote_url: str | None, source: str) -> bool:
    """Classify a resolved ``lanes.<tier>.remote_url`` as self-hosted infra.

    IM5 audit-note fold (C4 of config_unification.md): the pre-C4
    ``apply_peer_config_to_env`` set ``MAXIM_MAX_CLOUD_LANES=1`` as a
    side effect to mark peer-leader URLs as self-hosted infrastructure
    (so the cloud-lane gate didn't refuse them). Post-C4 the same
    classification happens here, gated on the resolve_setting source:

    - ``"config"`` or ``"env"`` with a non-null URL → self-hosted
    - ``"default"`` (no URL) → not applicable
    - any value → cloud opt-in stays explicit via
      ``config.json::cloud.enabled``; this function does NOT make
      cloud-routing decisions, only "is this remote_url a self-hosted
      peer URL?"
    """
    if not remote_url:
        return False
    return source in ("config", "env")


# Post-implementation Executor C1 fold: idempotency flag.
# _apply_lane_config_to_env populates env vars from config.json. Without
# this flag, a second invocation (e.g. from another build_primary_router
# call) sees the env vars set by the first call and re-attributes the
# field source from "config" to "env" — silently breaking C5's doctor
# source attribution. The cached `_lane_env_has_remote` lets callers
# get the original result without re-running the side-effect path.
_lane_env_applied: bool = False
_lane_env_has_remote: bool = False
# The config.json the last projection read (None: it read none), so the persisted-profile restore in the same lock
# hold decides on that config, not a second read (#2075 review).
_lane_env_cfg: Any = None
# #1411: which config.json generation the projection ran against, and every env var it wrote, with the value that
# was there before (None = unset) and the value it wrote. A config write moves the generation; the next projection
# first restores exactly these (only where the value is still the one it wrote), then projects the new config.
_lane_env_generation: int | None = None
_lane_env_written: dict[str, tuple[str | None, str]] = {}
# One projection at a time (#1411 review): a long-lived process (maxim serve) builds routers on several threads, and
# an undo-then-reproject must never be observed half done. Re-entrant: the projection's helpers call _project_env.
_lane_env_lock = threading.RLock()
# The env vars the solo cloud auto-detect exported at startup (``cli_utils.configure_cloud_solo_auto_detect``). It does
# not fire on a box with a leader, so a leader chosen later in the same process withdraws them.
_auto_detect_env: dict[str, str] = {}
# The small model a GPU-less start picks for itself, and whether MAXIM_LLM_PROFILE was set to it for that reason. Its own
# mark, not one of the ledgers above: the next projection undoes a recorded write (the box would lose its model),
# ``_auto_detect_env`` is withdrawn once a leader is configured (the box needs it if the leader is down), and
# ``mark_env_derived`` means a copy of config.json's own setting.
CPU_DEFAULT_PROFILE = "smollm-1.7b-instruct"
_cpu_default_set: bool = False
# Whether a GPU-less fallback ran in this process (:func:`choose_cpu_default`), whatever it chose: a profile that
# kept the default out can go later, and then the default comes back (:func:`_reexport_cpu_default`).
_gpu_less_start: bool = False


def record_auto_detect_env(name: str, value: str) -> None:
    """Remember that the cloud auto-detect, not the operator, set ``name``."""
    with _lane_env_lock:
        _auto_detect_env[name] = value


def exported_by_maxim(name: str) -> bool:
    """Whether ``name``'s value is one this process exported itself (config.json's, or the cloud auto-detect's), not
    the operator's. A value changed since is the operator's."""
    value = os.environ.get(name)
    with _lane_env_lock:
        written = _lane_env_written.get(name)
        return value is not None and (
            value == _auto_detect_env.get(name) or (written is not None and value == written[1])
        )


def _withdraw_cloud_auto_detect(cfg: Any, logger_obj: Any | None) -> None:
    """Unset what the cloud auto-detect exported once a leader is configured, as a restart would: its cloud profile
    otherwise clears the leader's URL in this process. A value changed since is the operator's and stays. Once a
    large-lane placement is saved, only its profile is withdrawn: as a build profile it outranked the placement's own
    model (#2075 review), and the placement's setup saved the cloud switches it needs."""
    from maxim.runtime.config_loader import resolve_setting

    if not _auto_detect_env:
        return
    if resolve_setting("lanes.large.remote_url", config=cfg)[0]:
        names = list(_auto_detect_env)
    elif cfg is not None and cfg.lanes.large.placement and "MAXIM_LLM_PROFILE" in _auto_detect_env:
        names = ["MAXIM_LLM_PROFILE"]
    else:
        return
    for name in names:
        if os.environ.get(name) == _auto_detect_env.pop(name):
            del os.environ[name]
    if logger_obj is not None:
        logger_obj.info("A leader or placement is configured: withdrew the cloud auto-detect (%s)", ", ".join(names))


def _reset_lane_env_applied() -> None:
    """Test-only helper: clear the lane-env once-per-startup flag and the peer.yml key-export warn-once flag.

    Pairs with :func:`maxim.runtime.config_loader.reset_config_cache`
    in the ``_isolate_config_json_env`` autouse fixture.
    """
    from maxim.runtime.config_loader import forget_derived_env

    global \
        _lane_env_applied, \
        _lane_env_has_remote, \
        _lane_env_generation, \
        _peer_yml_key_warned, \
        _lane_env_cfg, \
        _cpu_default_set, \
        _gpu_less_start
    _cpu_default_set = False
    _gpu_less_start = False
    _lane_env_applied = False
    _lane_env_has_remote = False
    _lane_env_cfg = None
    _lane_env_generation = None
    _peer_yml_key_warned = False
    for name in _lane_env_written:  # only this module's marks: it is their one writer
        forget_derived_env(name)
    _lane_env_written.clear()
    _auto_detect_env.clear()


def _project_env(
    name: str, value: str, *, unset_only: bool = False, overwrite: bool = False, derived: bool = False
) -> bool:
    """Write ``value`` to env var ``name`` as state derived from config.json, unless a value is already there (env
    wins), and record it so a later config write can undo exactly this write (#1411). ``unset_only`` keeps
    ``setdefault``'s meaning (an empty value counts as set); otherwise an empty value counts as unset, as the
    projection always did. ``overwrite`` writes regardless (a cap raised to admit config.json's CLOUD placements); the
    undo then restores the value it replaced. ``derived`` marks the value as config.json's own (a resolved key ref),
    BEFORE the write, so no reader ever sees it as an operator export (``config_loader.mark_env_derived``). True when
    it wrote."""
    from maxim.runtime.config_loader import mark_env_derived

    with _lane_env_lock:
        current = os.environ.get(name)
        if not overwrite and ((current is not None) if unset_only else bool((current or "").strip())):
            return False
        prior = _lane_env_written[name][0] if name in _lane_env_written else current
        if derived:  # an unwritten mark is inert: _env_is_derived compares it with the env's value
            mark_env_derived(name, value)
        os.environ[name] = value
        _lane_env_written[name] = (prior, value)
        return True


def apply_llm_profile_pin() -> bool:
    """Whether the operator pinned the run's LLM profile, exporting a ``config.json`` pin to ``MAXIM_LLM_PROFILE``.

    For the GPU-less fallbacks (``cli_utils.configure_cpu_fallback_model``, ``AgenticRuntimeMixin.
    _apply_llm_backend_fallback``), which run before any router build: there the served model comes from
    ``load_llm_config``, whose only input for the profile is the environment. A ``MAXIM_LLM_PROFILE`` stands as it
    is; a ``maxim config set llm.profile`` is exported through :func:`_project_env` (marked derived and recorded, so
    ``resolve_setting`` still reports it as config's own and a later config write undoes it, #1411), so a fallback
    never replaces it with its own CPU default. Before, both read only the environment, and the projection of the
    config pin came after the fallback had written its default (#1806 PR 2b-ii delta review). Reading the config
    here makes an unreadable config directory (``ConfigDirUnreadable``) refuse the start, fail closed as #1403 does."""
    from maxim.runtime.config_loader import resolve_setting

    if os.environ.get(
        "MAXIM_LLM_PROFILE", ""
    ).strip():  # an empty export is no pin: :func:`_reexport_cpu_default` agrees
        return True
    value, source = resolve_setting("llm.profile")
    profile = str(value or "").strip()
    if source != "config" or not profile:
        return False
    _project_env("MAXIM_LLM_PROFILE", profile, derived=True)
    return True


def export_cpu_default_profile() -> None:
    """Export the GPU-less default model, remembering that Maxim, not the operator, chose it.

    For both CPU fallbacks (:func:`choose_cpu_default`), after :func:`apply_llm_profile_pin` found no operator pin, and
    after any later projection that leaves the variable unset (:func:`_reexport_cpu_default`). The served model on a GPU-less
    box comes from ``load_llm_config``, whose only input for this default is the env, so it still reads as pinned:
    offline a missing default refuses by name (owner decision V31, fail closed; the lane-built router is #1737). It is
    not a request to run locally, though: see :func:`_outranks_cpu_default` for what it leaves in place."""
    global _cpu_default_set
    with _lane_env_lock:
        _cpu_default_set = True
        os.environ["MAXIM_LLM_PROFILE"] = CPU_DEFAULT_PROFILE


def choose_cpu_default() -> bool:
    """Both GPU-less fallbacks' one step (``cli_utils.configure_cpu_fallback_model``, ``AgenticRuntimeMixin.
    _apply_llm_backend_fallback``): remember that this process started without a GPU, then export the default unless
    the operator pinned a profile (:func:`apply_llm_profile_pin`). True when it exported."""
    global _gpu_less_start
    with _lane_env_lock:
        _gpu_less_start = True
    if apply_llm_profile_pin():
        return False
    export_cpu_default_profile()
    return True


def _reexport_cpu_default() -> None:
    """After each projection: a GPU-less process whose ``MAXIM_LLM_PROFILE`` is now unset gets the default back, as a
    restart would pick it. The profile that kept it out at the start can go in the same process: a setup that clears
    ``llm.profile`` (``save_leader``, ``apply_cloud_setup``, #2075), ``unset llm.profile``, or a leader withdrawing
    the cloud auto-detect's profile (:func:`_withdraw_cloud_auto_detect`, also at startup with a saved leader and a
    key). Without it the box had no model at all while the leader was down. It re-runs the fallback's own choice, so a
    saved ``llm.profile`` still goes first: the ``MAXIM_DISABLE_PEER_CONFIG`` projection undoes the fallback's pin
    without projecting it again (#2075 delta review)."""
    if _gpu_less_start and not os.environ.get("MAXIM_LLM_PROFILE", "").strip() and not apply_llm_profile_pin():
        export_cpu_default_profile()


def cpu_default_exported() -> bool:
    """Whether ``MAXIM_LLM_PROFILE`` holds :func:`export_cpu_default_profile`'s value, not an operator's choice."""
    with _lane_env_lock:
        return (
            _cpu_default_set
            and "MAXIM_LLM_PROFILE" not in _lane_env_written  # a config.json pin made since (_project_pin_...)
            and os.environ.get("MAXIM_LLM_PROFILE") == CPU_DEFAULT_PROFILE
        )


def _serves_cpu_default(profile: str | None) -> bool:
    """Whether a build handed ``profile`` would serve the GPU-less default: it names no model and nobody else did."""
    return not (profile or "").strip() and cpu_default_exported()


def _outranks_cpu_default(cfg: LaneConfig) -> bool:
    """Whether the GPU-less default leaves this lane's first choice in place: it is Maxim's pick for a model that runs
    here, not the operator's "run it here". A leader and a cloud placement stay. The default still serves offline,
    where neither can be dialled, and in place of a cloud placement when ``cloud.enabled`` is off or a leader is
    configured too: releases up to 1.3.6 left that placement behind when a leader was chosen after a cloud setup, so
    it does not say the operator wants this text sent there (``leader_report.cloud_model_over_leader``)."""
    from maxim.models.language.config import cloud_switch

    if _offline.is_offline():
        return False
    if not cfg.placement:
        return bool(cfg.remote_url)
    first = cfg.placement[0].origin
    return first is Origin.PEER or (first is Origin.CLOUD and not cfg.remote_url and cloud_switch() is not False)


def _say_what_replaced_a_saved_cloud_model(cfg: LaneConfig, log: Any | None) -> None:
    """A leader and a cloud placement are both saved, so the GPU-less default replaces both: say why."""
    from maxim.models.language.config import cloud_switch, llm_switched_off

    both = cfg.remote_url and cfg.placement and cfg.placement[0].origin is Origin.CLOUD
    if both and not _offline.is_offline() and cloud_switch() is not False and not llm_switched_off():
        (log or logging.getLogger(__name__)).warning(
            "A leader and a cloud model are both set up, and Maxim cannot tell which you chose last, so neither comes "
            "first: the model falls back to %s. To use the leader, set it up again. To use the cloud model, remove the leader "
            "(run `maxim peer forget`, or unset MAXIM_LANE_LARGE_REMOTE_URL) and restart.",
            CPU_DEFAULT_PROFILE,
        )


def _say_text_goes_to_the_cloud(
    lane_configs: dict[str, Any], router: Any, log: Any | None, profile: str | None
) -> None:
    """On a GPU-less box whose saved cloud placement serves (:func:`_outranks_cpu_default`), once per build. Never the
    placement's URL, which can hold a credential."""
    placement = getattr(lane_configs.get("large"), "placement", ())
    if not placement or placement[0].origin is not Origin.CLOUD or not _serves_cpu_default(profile):
        return
    if router is None or not router.enabled():  # the LLM is switched off: nothing is sent
        return
    if os.environ.get("MAXIM_CLOUD_LANE_LARGE_MODEL", "").strip():  # asked for on this command line, not saved
        return
    from maxim.runtime.leader_report import printable_model, switch_cloud_off

    used = [router._providers[key] for key in router._provider_order()]
    clouds = [p.get("model") for p in used if router._sends_to_cloud(p)]  # llm.json's can come first
    if not clouds:
        return
    (log or logging.getLogger(__name__)).warning(
        "This machine has no GPU, so runs use the cloud model you set up (%s): text goes to that provider and is "
        "billed. To keep it on this machine, %s (then restart)",
        printable_model(clouds[0]),
        switch_cloud_off(),
    )


def _project_pin_over_cpu_default(cfg: Any) -> None:
    """A ``llm.profile`` saved after the GPU-less default was exported replaces it, as a restart would. Recorded, so a
    config write that removes the pin brings the default back (#1411)."""
    if cfg is not None and cfg.llm.profile and cpu_default_exported():  # None: config.json did not load
        _project_env("MAXIM_LLM_PROFILE", str(cfg.llm.profile), overwrite=True, derived=True)


def restart_environ() -> dict[str, str]:
    """This process's environment for a re-exec of itself, to pass through ``child_env``: without the GPU-less default,
    which the new process picks again. Inherited, it would read there as the operator's own model."""
    dropped = "MAXIM_LLM_PROFILE" if cpu_default_exported() else None
    return {name: value for name, value in os.environ.items() if name != dropped}


def _project_env_if_current(name: str, value: str, *, derived_at: int | None, **kwargs: Any) -> bool:
    """:func:`_project_env` for a writer OUTSIDE the projection (the CLOUD-cap bump), only while
    the config generation its value was derived at (``derived_at``, from :func:`_project_lane_env_for_build`) is still
    the current one: after a config write the next build re-derives it, so a slow build never writes a stale value
    into the new config's state. ``derived_at=None`` (called outside a router build) writes. True when it wrote
    (delta review, #1411)."""
    from maxim.runtime.config_loader import config_generation

    with _lane_env_lock:
        if derived_at is not None and derived_at != config_generation():
            return False
        return _project_env(name, value, **kwargs)


def _undo_lane_env_projection() -> None:
    """Restore every env var the projection wrote whose value is still the one it wrote; one changed since (an
    operator export, another component) is left alone and forgotten (#1411)."""
    from maxim.runtime.config_loader import forget_derived_env

    with _lane_env_lock:
        for name, (prior, written) in list(_lane_env_written.items()):
            if os.environ.get(name) == written:
                if prior is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = prior
            forget_derived_env(name)  # after the restore: no reader sees our value unmarked
        _lane_env_written.clear()


def _project_lane_tier(tier: str, cfg: Any, logger_obj: Any | None) -> bool:
    """Project one tier's ``lanes.<tier>.*`` settings into ``MAXIM_LANE_<TIER>_*`` (env wins); True when the tier
    resolved a remote URL. Part of :func:`_apply_lane_config_to_env`; every write is recorded (#1411)."""
    from maxim.runtime.config_loader import resolve_api_key_ref, resolve_setting

    has_remote = False
    env_url = f"MAXIM_LANE_{tier.upper()}_REMOTE_URL"
    env_model = f"MAXIM_LANE_{tier.upper()}_REMOTE_MODEL"
    env_key = f"MAXIM_LANE_{tier.upper()}_REMOTE_API_KEY"
    env_timeout = f"MAXIM_LANE_{tier.upper()}_TIMEOUT_S"

    try:
        url, url_source = resolve_setting(f"lanes.{tier}.remote_url", config=cfg)
        model, _ = resolve_setting(f"lanes.{tier}.remote_model", config=cfg)
        key_ref, _ = resolve_setting(f"lanes.{tier}.remote_api_key_ref", config=cfg)
        timeout_s, timeout_source = resolve_setting(f"lanes.{tier}.timeout_s", config=cfg)
    except Exception as e:
        if logger_obj is not None:
            logger_obj.warning("Failed to resolve lanes.%s.* from config: %s", tier, e)
        return False

    # llm_timeout_scalability.md Stage 2: per-tier timeout passthrough.
    # Populate the env var so downstream backends + the leader proxy
    # see a single source of truth. Only set when source is non-default
    # (operator explicitly configured) so backend defaults remain in
    # play for unconfigured tiers.
    if timeout_s is not None and timeout_source != "default":
        _project_env(env_timeout, str(float(timeout_s)), derived=True)

    if url:
        # Set env var only if not already populated — preserves the
        # "env wins" precedence for downstream code.
        # every write here is a copy of a config.json setting, never an operator export: marked derived
        _project_env(env_url, url, derived=True)
        if model:
            _project_env(env_model, model, derived=True)
        if key_ref:
            # I-1 / I-2 fold: resolve the api_key_ref lazily here.
            # File path / keyring lookup. If unresolvable, leave the
            # env var unset — downstream lane construction will
            # surface BackendAuthFailed if the lane is actually used.
            resolved_key = resolve_api_key_ref(key_ref)
            if resolved_key:
                # config.json's key, not an operator export: resolve_setting keeps reporting the ref (the self-shadow)
                _project_env(env_key, resolved_key, derived=True)
        has_remote = True

        # Self-hosted classification (IM5 audit note)
        if classify_self_hosted_lane(url, url_source):
            _project_env("MAXIM_MAX_CLOUD_LANES", "1", unset_only=True)
    return has_remote


def _apply_lane_config_to_env(logger_obj: Any | None, *, restore_persisted: bool = False) -> bool:
    """:func:`_apply_lane_config_to_env_locked` under :data:`_lane_env_lock` (#1411). ``restore_persisted`` runs
    :func:`_restore_persisted_profile` in the SAME lock hold, on this projection's result: restored after the lock
    was released, a concurrent config write could let it act on a stale "no peer config" (delta review)."""
    with _lane_env_lock:
        has_remote = _apply_lane_config_to_env_locked(logger_obj)
        _reexport_cpu_default()  # before the restore: on a GPU-less box the default replaces a remembered --llm
        if restore_persisted:
            _restore_persisted_profile(has_remote, logger_obj)
        return has_remote


def _project_lane_env_for_build(logger_obj: Any | None, *, restore_persisted: bool = True) -> tuple[bool, int | None]:
    """The projection a router build runs (persisted-profile restore included, unless the build was handed its
    profile, #1538), and the config generation it ran at, read in the same lock hold. The build hands that
    generation to its later env writers (``_project_env_if_current(derived_at=...)``), so a slow build never writes
    a value derived from an older config into a newer config's state (#1411 delta review)."""
    with _lane_env_lock:
        return _apply_lane_config_to_env(logger_obj, restore_persisted=restore_persisted), _lane_env_generation


def _load_config_at_a_generation(load_config: Any, logger_obj: Any | None) -> tuple[Any, int]:
    """``load_config()`` and the config generation it really reflects. The peer.yml migration inside it writes
    config.json, which moves the generation, and a writer on ANOTHER thread can move it too (``config_writer``
    invalidates outside ``_lane_env_lock``). So: read the generation, load, and repeat while it moved; the stamp is
    the generation read before the last load, never a newer one, so a concurrent write always forces the next
    re-projection (#1411). Bounded: after three moves the stamp stays the older generation, which re-projects."""
    from maxim.runtime.config_loader import config_generation

    del logger_obj  # a load that fails raises (D1): nothing here to warn about
    cfg: Any = None
    generation = config_generation()
    for _ in range(3):
        generation = config_generation()
        # A config.json that cannot be read, parsed or validated raises, typed: projecting the defaults in its place
        # ran on a leader URL and settings the operator never chose (D1).
        cfg = load_config()
        if config_generation() == generation:
            break
    return cfg, generation


def _apply_lane_config_to_env_locked(logger_obj: Any | None) -> bool:
    """Populate ``MAXIM_LANE_<TIER>_REMOTE_*`` env vars from the unified
    config_loader precedence chain.

    Returns True iff at least one tier resolved a non-default
    ``remote_url`` (i.e., this Maxim is routing inference to a remote
    endpoint — leader or otherwise). Callers use this flag to suppress
    the persisted-model restore so a stale local profile doesn't
    silently override a self-hosted leader URL.

    Self-hosted classification (IM5 audit-note fold) sets
    ``MAXIM_MAX_CLOUD_LANES=1`` when a non-cloud URL is resolved, so
    the cloud-lane gate doesn't refuse self-hosted peer URLs.
    Cloud-provider opt-in stays explicit via
    ``config.json::cloud.enabled = true``.

    **Idempotent per config generation** (post-implementation Executor C1
    fold; #1411): the first call performs the env-population work and
    caches the result; later calls return the cached ``has_remote`` value
    without re-running ``resolve_setting`` or re-firing side effects, until
    a config.json write moves ``config_loader.config_generation()``. Then
    the call first restores exactly the env vars the projection wrote (so
    its own values are never re-attributed as ``source="env"`` by
    ``resolve_setting``, which would corrupt C5's doctor "Resolved Config"
    section) and projects the new config. Before #1411 it ran once per
    process, so a ``maxim serve`` never saw a ``/api/setup/*`` write that
    followed its first router build.
    """
    import os as _os

    from maxim.runtime.config_loader import config_generation

    global _lane_env_applied, _lane_env_has_remote, _lane_env_generation, _lane_env_cfg
    if _lane_env_applied and _lane_env_generation == config_generation():
        return _lane_env_has_remote
    # config.json was written since (#1411), or a writer before the first build recorded one (the GPU-less fallback's
    # apply_llm_profile_pin): undo our own writes, then project it afresh (#1806 PR 2b-ii delta review)
    if _lane_env_applied or _lane_env_written:
        _undo_lane_env_projection()
    # Applied only once this projection has its config: a load that raises (D1) leaves it unapplied, so the next
    # build loads again and refuses again.
    _lane_env_applied = False
    _lane_env_cfg = None

    # Cloud-dispatch escape hatch (Exp 37 fix 2026-06-07): when the harness
    # spawns a sub-sim with a cloud LARGE-tier profile (claude-*, gpt-*,
    # etc.), it sets MAXIM_DISABLE_PEER_CONFIG=1 so the sub-sim doesn't
    # silently re-populate MAXIM_LANE_LARGE_REMOTE_URL from peer.yml or
    # config.json — which would route LARGE through ``_MaximPeerBackend``
    # to whatever local-model leader the peer was previously configured
    # for, defeating the cloud-dispatch intent. The harness's PR #337 fix
    # explicitly blanked the env var, but ``setdefault`` semantics here
    # treat empty-string-set as functionally-equivalent-to-unset and
    # re-populated from config. This gate is the targeted fix: when the
    # env var is set (truthy), short-circuit to no-remote-routing so the
    # router falls back to the profile's default backend (e.g.,
    # ``_AnthropicBackend`` for ``claude-sonnet-*``).
    if _peer_config_disabled():
        if logger_obj is not None:
            logger_obj.info(
                "MAXIM_DISABLE_PEER_CONFIG=%s — skipping peer.yml + config.json "
                "lane routing. Router will use profile-default backend for each tier.",
                _os.environ.get("MAXIM_DISABLE_PEER_CONFIG", "").strip().lower(),
            )
        _lane_env_generation = config_generation()  # read before the read below, so a write during it re-projects
        _lane_env_has_remote = False
        _lane_env_cfg = _config_placements_read(logger_obj)
        _lane_env_applied = True
        return False

    try:
        from maxim.runtime.config_loader import (
            load_config,
            resolve_setting,
        )
    except Exception as e:
        if logger_obj is not None:
            logger_obj.warning("Failed to import config_loader for lane config: %s", e)
        return False

    # Load config.json so resolve_setting can consult it. The IM5
    # auto-migration shim fires inside load_config() if peer.yml →
    # config.json migration conditions match (config.json absent +
    # peer.yml present + cloudflared absent).
    cfg, _lane_env_generation = _load_config_at_a_generation(load_config, logger_obj)
    _lane_env_applied = True
    _lane_env_cfg = cfg
    _withdraw_cloud_auto_detect(cfg, logger_obj)
    _project_pin_over_cpu_default(cfg)

    # Post-implementation field-coverage fold (2026-06-02): C4's
    # original _apply_lane_config_to_env only populated the
    # MAXIM_LANE_<TIER>_REMOTE_* env vars from config.json. Other
    # absorbed fields — MAXIM_LLM_PROFILE, MAXIM_LLM_ENABLED,
    # MAXIM_LLM_N_CTX, MAXIM_AUTO_DOWNLOAD_MODELS — were resolved by
    # ``resolve_setting`` (so they appeared in C5's "Resolved Config"
    # section) but never reached the legacy env-var-reading code at
    # detect_tiers / the pre-upgrade pin (dormant since 2026-12-30) / llama-cpp-server
    # spawn. Result: a Mac Mini with config.json::llm.profile=
    # mistral-small-24b would still spawn qwen2.5-14b because tier
    # detection picked the hardware-best heuristic. Fix here mirrors
    # the lane-routing pattern: setdefault from config.json for the
    # full llm.* + auto_spawn.* surface so env values still win and
    # the legacy reader paths pick up config.json values seamlessly.
    _llm_env_map: tuple[tuple[str, str], ...] = (
        ("llm.profile", "MAXIM_LLM_PROFILE"),
        ("llm.n_ctx", "MAXIM_LLM_N_CTX"),
        ("llm.backend", "MAXIM_LLM_BACKEND"),
    )
    for field_path, env_name in _llm_env_map:
        try:
            value, source = resolve_setting(field_path, config=cfg)
        except Exception:
            continue
        # A default backend is nobody's choice: exported, it overrode llm.json's and the profile's own (#2043).
        if value is None or value == "" or (field_path == "llm.backend" and source == "default"):
            continue
        _project_env(env_name, str(value))

    # Booleans need str("1") / str("0") rendering since the legacy
    # readers use the truthy/falsy set.
    for field_path, env_name in (
        ("llm.enabled", "MAXIM_LLM_ENABLED"),
        ("llm.auto_download", "MAXIM_AUTO_DOWNLOAD_MODELS"),
    ):
        try:
            value, source = resolve_setting(field_path, config=cfg)
        except Exception:
            continue
        # Only propagate when config or env explicitly set the value
        # — defaults shouldn't write env vars (that would shadow a
        # subsequent operator opt-out via shell unset).
        if source == "default":
            continue
        _project_env(env_name, "1" if value else "0")

    has_remote = False
    for tier in ("large", "medium", "small"):
        has_remote = _project_lane_tier(tier, cfg, logger_obj) or has_remote

    # peer.yml fallback (deprecated compat-read): only when no lane resolved a URL via env or config.json.
    if not has_remote:
        has_remote = _project_peer_yml_fallback(logger_obj)

    _lane_env_has_remote = has_remote
    return has_remote


_peer_yml_key_warned = False


def _peer_yml_key_export_fix() -> str:
    """The remedy for the peer.yml key export, by case. ``maxim peer connect`` sets ``role=peer`` in config.json,
    which outranks cloudflared in role detection, so on a box with a cloudflared config (the leader-with-stale-peer.yml
    case the migration skips) it would turn a leader into a peer: there the stale peer.yml is the thing to remove."""
    from maxim.peer.config import peer_config_path
    from maxim.runtime.role import _cloudflared_config_exists

    peer_connect = "`maxim peer connect <url>` moves the URL and key into config.json and a mode-0600 key file."
    if _cloudflared_config_exists() is not None:
        return (
            f"This machine has a cloudflared config, so it may be a leader: if it is, delete the stale "
            f"{peer_config_path()}. If it is a peer, {peer_connect}"
        )
    return peer_connect


def _project_peer_yml_fallback(logger_obj: Any | None) -> bool:
    """Project ``lanes.large.*`` from a still-present ``peer.yml`` (deprecated compat-read; the IM5 auto-migration
    did not fire, e.g. cloudflared present), with a deprecation log. Keeps the leader-with-stale-peer.yml case working
    while the operator migrates. True when peer.yml supplied the lane.

    Post-implementation Executor C2 fold: this replicates the controlled env-population pattern instead of calling
    the legacy ``apply_peer_config_to_env`` shim, so the #1411 undo records every write.

    The first key export per process WARNS with the migration command (1.3.6 redaction item 6, option A;
    ``docs/plans/peer_yml_key_export_approach.md``). No write here is marked derived (``mark_env_derived`` means "a
    copy of config.json's own setting", and peer.yml is not config.json): marking the key alone split the URL from
    its key in ``resolve_setting`` and dropped the key from doctor's migration script (owner, 2026-12-06, after
    review). The key still reaches ``os.environ``, so child processes inherit it: option B is its own PR."""
    global _peer_yml_key_warned
    try:
        from maxim.peer.config import read_peer_config, register_leader_endpoint

        peer_cfg = read_peer_config()
        if peer_cfg is None:
            return False
        if peer_cfg.url:
            _project_env("MAXIM_LANE_LARGE_REMOTE_URL", peer_cfg.url)
        if peer_cfg.api_key and _project_env("MAXIM_LANE_LARGE_REMOTE_API_KEY", peer_cfg.api_key):
            with _lane_env_lock:
                first = not _peer_yml_key_warned
                _peer_yml_key_warned = True
            if first:  # _lane_env_lock is an RLock: the build already holds it here
                from maxim.utils.logging import user_warn

                user_warn(
                    "The leader key comes from the deprecated peer.yml and is exported to "
                    "MAXIM_LANE_LARGE_REMOTE_API_KEY, which child processes inherit.",
                    fix=_peer_yml_key_export_fix(),
                    source="config",
                    event="peer_yml_key_export",
                )
        if peer_cfg.model:
            _project_env("MAXIM_LANE_LARGE_REMOTE_MODEL", peer_cfg.model)
        # peer.yml URL is self-hosted infrastructure by definition
        _project_env("MAXIM_MAX_CLOUD_LANES", "1", unset_only=True)
        # Preserve the legacy register_leader_endpoint side effect so downstream http callers can resolve the
        # "leader" named endpoint.
        register_leader_endpoint(peer_cfg.url)
        if logger_obj is not None:
            logger_obj.info(
                "config: lanes.large.* resolved from peer.yml (deprecated — run `maxim peer connect <url>` to "
                "migrate to config.json)."
            )
        return True
    except Exception as e:
        if logger_obj is not None:
            logger_obj.warning("Failed to load peer.yml fallback: %s", e)
        return False


def _maybe_pin_pre_upgrade_profile() -> None:
    """The one-time pre-upgrade pin (peer_leader_flexibility_plan F0.3): now writes its marker and never pins.

    Dormant since 2026-12-30 (owner decision, #2075 review): the pin froze a leader that ran a version from before
    the P4a tier table (shipped 2026-04-11) to that table's choice, so an upgrade would not swap its model. Whether a
    machine ever ran such a version was guessed from ``util/`` having files, and the current version writes there
    too (a first router build, ``maxim doctor``'s advisory cache, the probe cache), so a new GPU install was pinned
    to ``llama-2-13b-chat`` for good, with no notice, over the tier table and over a cloud or leader setup. A missed
    pin only means a machine picks from today's table, as any new install does. Still called by every router build;
    the marker (``util/tier_pinned_at_upgrade``) records that the migration is spent, so an older Maxim run on the
    same data home (a downgrade, a second install) skips its pin too. Resurrecting the pin needs a signal only an
    older version left, not ``util/`` content.
    """
    from maxim.utils.paths import data_home

    try:
        marker = data_home() / "util" / "tier_pinned_at_upgrade"
        written = marker.exists()
    except OSError as e:  # a data home that cannot be made or searched: the build reports it where it writes
        logger.debug("Pre-upgrade pin marker not resolved: %s", e)
        return
    if not written:
        _write_pin_marker(marker)


def _write_pin_marker(marker_path: Any) -> None:
    """Touch the marker file that records the pre-upgrade pin as spent. Swallows errors: a marker not written
    is written by the next build, and the dormant pin never pins (`_maybe_pin_pre_upgrade_profile`).
    """
    try:
        marker_path.parent.mkdir(parents=True, exist_ok=True)
        marker_path.touch()
    except OSError as e:
        logger.debug("Could not write pin marker %s: %s", marker_path, e)


# Extracted to llm_server.py — mutable globals accessed via module reference
# to avoid Python's import-by-value semantics splitting the state.
import maxim.runtime.llm_server as _server_mod  # noqa: E402

# Re-export functions for backward compatibility (functions are safe to re-export)
from maxim.runtime.llm_server import (  # noqa: F401, E402
    stop_active_spawner,
    register_router,
    _find_active_routers,
    _model_state_file,
    read_persisted_model as _read_persisted_model,
    write_persisted_model as _write_persisted_model,
    profile_has_local_file as _profile_has_local_file,
)

# Mutable globals — access via _server_mod to keep a single source of truth.
# DO NOT import these by name (e.g. `from llm_server import _active_spawner`)
# because Python binds by value at import time and assignments diverge.
_swap_lock = _server_mod._swap_lock  # Lock is safe (same object reference, never reassigned)


# ─── env var plumbing ─────────────────────────────────────────────────────

_DEFAULT_MAX_BACKENDS = 2
_DEFAULT_MAX_CLOUD_LANES = 0


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return max(0, int(raw))
    except ValueError:
        return default


# ─── URL classification (cloud vs self-hosted) ────────────────────────────


def _host_is_private(host: str) -> bool:
    """True if host is localhost, a private IP, or resolves to one.

    Mirrors the SSRF logic in openai_backend.py so classification stays
    consistent. Resolution failure is treated as "not private" (fail safe —
    assume cloud if we can't tell).
    """
    if not host:
        return False
    try:
        import ipaddress

        addr = ipaddress.ip_address(host)
        return addr.is_private or addr.is_loopback or addr.is_link_local or addr.is_reserved
    except ValueError:
        pass
    if host.lower() in ("localhost", "local.home", "local"):
        return True
    try:
        addrinfos = socket.getaddrinfo(host, None, proto=socket.IPPROTO_TCP)
    except Exception:
        return False
    for info in addrinfos:
        ip = info[4][0]
        try:
            import ipaddress

            addr = ipaddress.ip_address(ip)
            if not (addr.is_private or addr.is_loopback or addr.is_link_local or addr.is_reserved):
                return False
        except ValueError:
            return False
    return True


def _is_cloud_url(remote_url: str | None) -> bool:
    """Classify a remote_url as cloud (True) or self-hosted (False).

    None/empty → False (handled elsewhere). Unparseable → True (fail safe:
    treat as cloud so gates engage).
    """
    if not remote_url:
        return False
    try:
        parsed = urlparse(remote_url)
    except Exception:
        logger.warning("Could not parse remote URL %r — treating as private (fail-closed)", remote_url)
        return False
    host = parsed.hostname or ""
    return not _host_is_private(host)


# ─── placement derivation (lane_capability_placement_split.md, Phase 1) ─────
#
# The placement axis (Origin/ProviderPlacement) is introduced additively. In
# Phase 1 it is NOT yet wired into dispatch — ``get_backend`` / ``_build_*`` /
# ``_classify`` still drive routing off the legacy LaneConfig fields. These
# helpers are the one-way back-compat shim + resolver scaffolding: they derive
# a placement tuple from the legacy fields and reproduce ``_classify``'s exact
# kind classification, so Phase 2 can switch dispatch to read ``origin`` with a
# proven before/after equivalence. Derivation direction is one-way: env /
# tier-detection / auto-spawn keep landing in the legacy fields; placement is
# computed from them when ``cfg.placement == ()``.


def derive_placement(cfg: LaneConfig, *, peer_owned: bool) -> tuple[ProviderPlacement, ...]:
    """Derive the ordered placement for a lane from its legacy fields.

    Reproduces :meth:`LaneBackendManager._classify`'s exact origin
    classification so that, until Phase 2 wires placement into dispatch,
    every existing config yields identical routing:

    - ``remote_url`` set + ``peer_owned`` → ``PEER`` (own infra behind a tunnel)
    - ``remote_url`` set, not peer-owned → ``CLOUD`` if the host is public else
      ``PEER`` (the ``_is_cloud_url`` split)
    - no ``remote_url`` but a ``model_profile`` → ``LOCAL`` — **even when the
      profile names a cloud model** (the ``--cloud-lane`` case). This matches
      ``_classify`` returning ``"local"`` for a cloud-profile-with-no-URL lane,
      which is load-bearing: such lanes must NOT count against
      ``MAXIM_MAX_CLOUD_LANES`` (they are gated by ``_validate_cloud_config``
      instead). Phase 3 re-expresses ``--cloud-lane`` as a real CLOUD placement
      and preserves the cap accounting via the ``cli_utils`` cap bump.
    - neither profile nor URL → ``()`` (the ``get_backend`` None-gate case).

    If ``cfg.placement`` is already populated it is returned verbatim — an
    explicit producer wins over derivation.
    """
    if cfg.placement:
        return cfg.placement
    if cfg.remote_url:
        if peer_owned:
            origin = Origin.PEER
        else:
            origin = Origin.CLOUD if _is_cloud_url(cfg.remote_url) else Origin.PEER
        return (
            ProviderPlacement(
                origin=origin,
                model=cfg.remote_model or cfg.model_profile,
                url=cfg.remote_url,
                api_key=cfg.remote_api_key,
                timeout_s=cfg.remote_timeout_s,
            ),
        )
    if cfg.model_profile:
        return (
            ProviderPlacement(
                origin=Origin.LOCAL,
                model=cfg.model_profile,
                timeout_s=cfg.remote_timeout_s,
            ),
        )
    return ()


def primary_placement(cfg: LaneConfig, *, peer_owned: bool) -> ProviderPlacement | None:
    """The primary (first / index-0) placement entry, or ``None`` for an empty lane.

    Purely positional — NOT a health/eligibility resolution. First-healthy
    failover across an ordered placement rides on ``LLMRouter``'s
    ``provider_priority`` per the plan's scope decision; do NOT bolt selection
    logic onto this helper.
    """
    placement = derive_placement(cfg, peer_owned=peer_owned)
    return placement[0] if placement else None


def placement_kind(placement: tuple[ProviderPlacement, ...]) -> str:
    """Map a placement tuple to a legacy ``_classify`` kind string.

    Keys off the PRIMARY (first) entry's origin so the result matches
    ``_classify`` exactly: ``PEER`` → ``"self-hosted"``, ``CLOUD`` →
    ``"cloud"``, ``LOCAL`` → ``"local"``. Empty → ``"local"`` (matches
    ``get_lane_kind``'s None-cfg / no-backend default).
    """
    if not placement:
        return "local"
    origin = placement[0].origin
    if origin is Origin.PEER:
        return "self-hosted"
    if origin is Origin.CLOUD:
        return "cloud"
    return "local"


# ─── exceptions ───────────────────────────────────────────────────────────


class BackendGateError(RuntimeError):
    """Raised when a safety gate refuses to construct a backend."""


# ─── manager ──────────────────────────────────────────────────────────────


class LaneBackendManager:
    """Owns the lane → backend mapping for multi-LLM operation.

    Lanes are now tier-based (large/medium/small). The optional
    ``function_router`` maps function names to tiers with fallback chains.
    """

    def __init__(
        self,
        lane_configs: dict[str, LaneConfig],
        *,
        max_backends: int | None = None,
        max_cloud_lanes: int | None = None,
        peer_owned: bool = False,
        function_router: Any | None = None,
        profile_override: str | None = None,
    ) -> None:
        self._configs: dict[str, LaneConfig] = dict(lane_configs)
        self._profile_override = profile_override
        # The profiles its build's preflight left missing (refused, failed or declined), set by build_primary_router:
        # a later consent check in the same build reads it so the operator is not asked twice (#1396 bullet 2).
        self.declined_profiles: frozenset[str] = frozenset()
        # The models the router this build returns could not use, profile -> LocalModelUnavailable cause: the large
        # lane's preflight declines and the run seam's own refusal (build_run_router). A caller that never asks (the
        # console's talk) names exactly these, so it never points at another lane's model (#1658 review round).
        self.unusable_models: dict[str, str] = {}
        self._backends: dict[str, Any] = {}
        self._cloud_lanes: set[str] = set()
        self._peer_owned = peer_owned
        self._function_router = function_router
        self._lock = threading.Lock()
        self._max_backends = (
            max_backends
            if max_backends is not None
            else _env_int("MAXIM_MAX_CONCURRENT_BACKENDS", _DEFAULT_MAX_BACKENDS)
        )
        self._max_cloud_lanes = (
            max_cloud_lanes
            if max_cloud_lanes is not None
            else _env_int("MAXIM_MAX_CLOUD_LANES", _DEFAULT_MAX_CLOUD_LANES)
        )
        # Phase 8: per-lane metrics (shared with LeaderProxy via singleton)
        from maxim.models.language.lane_metrics import get_metrics_registry

        self._metrics_registry = get_metrics_registry()
        # Pre-create metrics for all configured lanes
        for lane_name in self._configs:
            self._metrics_registry.get(lane_name)

    @property
    def profile_override(self) -> str | None:
        """The profile its build was handed (``build_primary_router(profile=)``, #1538), fixed at construction. It
        wins over MAXIM_LLM_PROFILE for every lane this manager builds, then or later, as that env var does."""
        return self._profile_override

    @property
    def lanes(self) -> tuple[str, ...]:
        return tuple(self._configs.keys())

    @property
    def max_backends(self) -> int:
        return self._max_backends

    @property
    def max_cloud_lanes(self) -> int:
        return self._max_cloud_lanes

    def get_lane_kind(self, lane: str) -> str:
        """Return the classification of a lane: 'cloud', 'self-hosted', or 'local'."""
        cfg = self._configs.get(lane)
        if cfg is None:
            return "local"
        return self._classify(cfg)

    def has_cloud_placement(self) -> bool:
        """True if ANY lane names a CLOUD origin anywhere in its placement.

        Unlike ``get_lane_kind``/``_classify`` (which key off the PRIMARY
        placement only), this counts cloud PRESENCE — primary or fallback
        tail. NOTE: a cloud profile with no URL derives as LOCAL and is
        invisible here — anything deciding whether cloud spend is possible
        must use :meth:`has_cloud_billing_surface`, which closes that
        blind spot.
        """
        return any(
            entry.origin is Origin.CLOUD
            for cfg in self._configs.values()
            for entry in derive_placement(cfg, peer_owned=self._peer_owned)
        )

    def serves_through_fallback(self) -> bool:
        """Whether the run's model calls go to the fallback router rather than the primary lane (#1781).

        True when no primary-lane backend was built: no primary lane, one with no model, or one whose backend build
        returned None. ``build_run_router`` builds the fallback (``fallback_router_profile``'s model) in every such
        case. Meaningful only after ``get_backend(PRIMARY_LANE_TIER)`` ran: before it, nothing is built and this says
        True, which errs toward checking the fallback (the fail-closed direction for billing)."""
        return PRIMARY_LANE_TIER not in self._backends

    def has_cloud_billing_surface(self) -> bool:
        """True if ANYTHING in this manager's config could bill a cloud call.

        The startup "Cost tracking disabled (no cloud billing configured)"
        banner keys off this — so it must fail CLOSED (return True when unsure):
        wrongly printing "disabled" on a billing config is the expensive
        direction. Three surfaces, any one of which means cloud spend is
        possible:

        1. A CLOUD origin anywhere in any lane's placement (primary or
           fallback tail) — remote_url cloud lanes, explicit placements,
           ``--cloud-lane`` / ``--cloud-fallback`` (both materialized into
           placement before the banner prints).
        2. A cloud PROFILE with no URL (``--llm claude-sonnet``) — derives
           a LOCAL placement by design (the MAXIM_MAX_CLOUD_LANES cap
           exemption) but dispatches to a real metered cloud backend.
           This is the highest-spend headline path; ``has_cloud_placement``
           alone would print "disabled" on it.
        3. Cloud dispatch globally enabled (``cloud.enabled`` /
           MAXIM_LLM_CLOUD_ENABLED / llm.json) — a user llm.json
           ``providers`` table can carry cloud entries in
           ``provider_priority`` that the lane placement view can't see.

        Surfaces 1 and 2 read only the lanes a consumer resolves (``SERVED_LANE_TIERS``, #1781): a medium or small
        cloud placement is never built, so it bills nothing.
        """
        served = [cfg for lane, cfg in self._configs.items() if lane in SERVED_LANE_TIERS]
        if any(e.origin is Origin.CLOUD for cfg in served for e in derive_placement(cfg, peer_owned=self._peer_owned)):
            return True
        try:
            from maxim.models.language.config import get_profile, normalize_llm_profile

            models = [e.model or "" for cfg in served for e in derive_placement(cfg, peer_owned=self._peer_owned)]
            if self.serves_through_fallback():
                # The run's model calls go to the fallback router, which may serve a metered cloud profile: a GPU-less
                # box with --llm claude-sonnet (the tier table put it on the unserved medium lane), or a large lane
                # whose backend build returned None (#1781).
                models.append(fallback_router_profile(self.profile_override) or "")
            for model in models:
                # Normalize first: the lane may carry an alias
                # ("claude-sonnet") rather than the canonical profile
                # key ("claude-sonnet-4-6") depending on which path
                # populated model_profile.
                key = normalize_llm_profile(model) or model
                if (get_profile(key) or {}).get("cloud"):
                    return True
        except Exception:
            return True  # can't inspect → don't claim cost tracking is inert
        try:
            from maxim.models.language.config import load_llm_config

            if load_llm_config(profile_override=self.profile_override).cloud_enabled:
                return True
        except Exception:
            return True  # fail closed, same reasoning
        return False

    def metrics_snapshot(self) -> dict[str, dict[str, Any]]:
        """Thread-safe snapshot of all per-lane metrics."""
        return self._metrics_registry.snapshot()

    def get_metrics(self, lane: str) -> Any:
        """Get the LaneMetrics instance for a lane."""
        return self._metrics_registry.get(lane)

    def describe(self) -> dict[str, dict[str, Any]]:
        """Snapshot of lane assignments, for logging/diagnostics."""
        out: dict[str, dict[str, Any]] = {}
        for lane, cfg in self._configs.items():
            out[lane] = {
                "profile": cfg.model_profile,
                "device": cfg.device,
                "n_gpu_layers": cfg.n_gpu_layers,
                "remote_url": cfg.remote_url,
                "kind": self._classify(cfg),
                "loaded": lane in self._backends,
            }
        return out

    def get_backend(self, lane: str) -> Any | None:
        """Return the backend for `lane`, constructing it on first call."""
        cfg = self._configs.get(lane)
        if cfg is None:
            return None
        # Phase 2: gate on the resolved placement (honors an explicit
        # cfg.placement; equivalent to the legacy "no profile and no remote_url"
        # check for every derived placement, since derive_placement returns ()
        # iff both legacy fields are empty).
        placement = derive_placement(cfg, peer_owned=self._peer_owned)
        if not placement:
            return None

        with self._lock:
            cached = self._backends.get(lane)
            if cached is not None:
                return cached
            self._check_backend_cap()
            kind = placement_kind(placement)
            if kind == "cloud":
                self._check_cloud_lane_cap(lane)
            backend = self._build_backend(cfg, placement)
            if backend is not None:
                self._backends[lane] = backend
                if kind == "cloud":
                    self._cloud_lanes.add(lane)
            return backend

    @property
    def function_router(self) -> Any | None:
        """The FunctionRouter attached to this manager (if any)."""
        return self._function_router

    def set_function_router(self, router: Any) -> None:
        """Attach or replace the FunctionRouter."""
        self._function_router = router

    def get_backend_for_function(self, function: str) -> tuple[Any | None, str]:
        """Resolve a function name to a tier and return (backend, tier_name).

        Uses the attached ``FunctionRouter`` to map function → tier.
        Falls back to ``get_backend(function)`` if no router is set (treats
        the function name as a literal lane name — backward compat).

        Returns:
            (backend, tier_name) tuple. Backend may be None if the tier
            has no model configured.

        Raises:
            TierRestrictionError / TierUnavailableError from FunctionRouter
            if the function's tier isn't available.
        """
        if self._function_router is not None:
            tier, _boost = self._function_router.resolve(function)
            return self.get_backend(tier), tier
        return self.get_backend(function), function

    def unload_all(self) -> None:
        """Release all cached backends. Best-effort; swallows exceptions."""
        with self._lock:
            for backend in self._backends.values():
                unload = getattr(backend, "unload", None)
                if callable(unload):
                    try:
                        unload()
                    except Exception:
                        pass
            self._backends.clear()
            self._cloud_lanes.clear()

    # ─── classification ───────────────────────────────────────────────────

    def _classify(self, cfg: LaneConfig) -> str:
        """Classify a lane as ``"local"`` / ``"self-hosted"`` / ``"cloud"``.

        Phase 2 (lane_capability_placement_split.md): reads the **primary
        placement's origin** instead of URL-sniffing ``cfg.remote_url`` here.
        ``derive_placement`` honors an explicit ``cfg.placement`` (Phase 3
        producers) and otherwise derives a 1-element placement from the legacy
        fields — reproducing the prior URL-sniff classification **exactly** for
        every existing config (the URL-sniff now lives once inside
        ``derive_placement``'s legacy path, not at every dispatch site). The
        equivalence to the pre-Phase-2 logic is pinned by the frozen legacy
        oracle in ``tests/unit/test_lane_placement.py``.
        """
        return placement_kind(derive_placement(cfg, peer_owned=self._peer_owned))

    # ─── gates ────────────────────────────────────────────────────────────

    def _check_backend_cap(self) -> None:
        if len(self._backends) >= self._max_backends:
            raise BackendGateError(
                f"Refusing to create backend: already caching {len(self._backends)} "
                f"(limit MAXIM_MAX_CONCURRENT_BACKENDS={self._max_backends}). "
                "Raise the env var or call unload_all() first."
            )

    def _check_cloud_lane_cap(self, lane: str) -> None:
        if lane in self._cloud_lanes:
            return  # already counted
        if len(self._cloud_lanes) >= self._max_cloud_lanes:
            raise BackendGateError(
                f"Refusing to create cloud backend for lane '{lane}': "
                f"cloud-lane count would exceed MAXIM_MAX_CLOUD_LANES="
                f"{self._max_cloud_lanes}. Raise the env var to permit cloud use."
            )

    # ─── backend construction ─────────────────────────────────────────────

    def _build_backend(self, cfg: LaneConfig, placement: tuple[ProviderPlacement, ...] | None = None) -> Any | None:
        # Phase 2: dispatch on the primary placement's origin rather than
        # sniffing cfg.remote_url. LOCAL → profile-driven local router (which
        # also serves --cloud-lane cloud profiles); CLOUD / PEER → remote router.
        # Equivalent to the prior `if cfg.remote_url` for every derived
        # placement (LOCAL ⟺ no remote_url; CLOUD/PEER ⟺ remote_url set).
        #
        # ``placement`` is the already-resolved tuple threaded from
        # ``get_backend`` so we don't re-derive (re-derivation re-runs the
        # ``_is_cloud_url`` DNS probe). It's optional for standalone/test
        # callers, who get a fresh derivation.
        if placement is None:
            placement = derive_placement(cfg, peer_owned=self._peer_owned)
        if not placement:
            return None
        # Phase 3: the builders compile the backend from the resolved primary
        # PLACEMENT (model / url / api_key / timeout_s), not the legacy
        # LaneConfig fields. For a DERIVED placement these mirror the legacy
        # fields exactly (byte-for-byte equivalent); for an EXPLICIT
        # cfg.placement (config.json / re-expressed CLI flags) the placement is
        # authoritative — which is what makes capability × placement
        # independent. (This replaces the Phase-2 fence that raised on explicit
        # placements.) Lane-level hardware tuning (n_gpu_layers, device, n_ctx,
        # kv_quant_mode) stays on LaneConfig — it is not a placement preference.
        #
        # Coherence note: removing the fence traded loud construction-time
        # failure for runtime failure on a MALFORMED explicit placement. Derived
        # placements are always coherent; explicit placements are validated at
        # their producer boundary — config.json at load (Phase 3b, via
        # worker_pool.validate_placement_coherence: PEER needs url, LOCAL needs
        # model, CLOUD needs url-or-model) and CLI edits in Phase 3c.
        primary = placement[0]
        # Dispatch on the primary origin:
        # - LOCAL → profile-driven local router.
        # - CLOUD *profile* (no url, e.g. claude-sonnet) → ALSO the profile-
        #   driven path: load_llm_config resolves the cloud profile to the right
        #   backend (anthropic/openai). _build_remote_backend assumes an
        #   openai-compatible base_url and would mis-build a cloud profile.
        #   (Derived CLOUD always carries a url, so this only affects explicit
        #   cloud-profile placements — no regression.)
        # - CLOUD with url / PEER → explicit remote URL via _build_remote_backend.
        if primary.origin is Origin.LOCAL or (primary.origin is Origin.CLOUD and not primary.url):
            return self._build_local_backend(cfg, primary)
        return self._build_remote_backend(cfg, primary, kind=placement_kind(placement))

    def _build_local_backend(self, cfg: LaneConfig, primary: ProviderPlacement | None = None) -> Any | None:
        """Construct a local LLMRouter for a lane.

        Phase 3: the served profile comes from the resolved placement
        (``primary.model``); for a derived placement that equals
        ``cfg.model_profile``. Hardware tuning (``n_gpu_layers`` etc.) stays on
        ``LaneConfig``. ``primary`` is optional for standalone/test callers,
        who get a fresh derivation.
        """
        try:
            from maxim.models.language.config import load_llm_config, open_for_cloud, with_cloud_settings
            from maxim.models.language.router import LLMRouter
        except Exception as e:
            logger.warning("Language model modules not available: %s", e)
            return None

        if primary is None:
            primary = primary_placement(cfg, peer_owned=self._peer_owned)
        own = primary.model if primary else cfg.model_profile
        # A lane that kept its cloud model (_outranks_cpu_default) serves it, not the exported default.
        kept = primary is not None and primary.origin is Origin.CLOUD and _serves_cpu_default(self.profile_override)
        profile = own if kept else _build_profile(self.profile_override) or own
        try:
            llm_config = load_llm_config(profile_override=profile)
        except Exception as e:
            logger.warning("Failed to load LLM config for profile %r: %s", profile, e)
            return None

        # An explicit CLOUD-origin primary (cloud profile, no url) routes here
        # for correct backend selection; the operator explicitly chose cloud, so
        # enable cloud dispatch (the cloud-lane cap + _validate_cloud_config key/
        # cost gates still apply at the get_backend + router layers).
        if primary is not None and primary.origin is Origin.CLOUD:
            # Carry the placement's resolved key IN CONFIG (LLMConfig.api_key)
            # so the backend reads it directly — never via os.environ mutation.
            # The previous setdefault made a re-keyed cloud setup unrecoverable
            # in-process: the first build's stale key was indistinguishable
            # from an operator export and won forever (post-merge review
            # Exec #3; also removes that fold's silent except-pass, Arch #2).
            # An operator-exported env key still wins at the backend (env >
            # config precedence).
            llm_config = open_for_cloud(llm_config)
            if primary.api_key:
                llm_config = dataclasses.replace(llm_config, api_key=primary.api_key)

        if "MAXIM_LLM_N_GPU_LAYERS" not in os.environ:
            try:
                llm_config = dataclasses.replace(llm_config, n_gpu_layers=cfg.n_gpu_layers)
            except Exception:
                pass  # Non-fatal config tweak; original config is still usable

        # Fallback injection — EXACTLY ONE path (the Phase-3c double-injection
        # guard, keyed on the cfg.placement FIELD):
        # - explicit cfg.placement → tail-inject placement[1:] (placement-driven
        #   multi-element compile; the placement is authoritative).
        # - derived (cfg.placement == ()) → legacy env-driven --cloud-fallback,
        #   unchanged behavior.
        if cfg.placement:
            llm_config = _inject_placement_tail(llm_config, cfg.placement[1:], lane_name=cfg.name, logger=logger)
        else:
            llm_config = self._maybe_inject_cloud_fallback(cfg, llm_config)
        llm_config = with_cloud_settings(llm_config)

        # Plan 4 C4: inject drain constraint so drained mesh nodes are
        # skipped during dispatch. Returns None (no-op) for non-mesh
        # installs or when no provider URL matches any mesh node.
        drain_constraint = None
        auto_drain_callback = None
        try:
            from maxim.peer.mesh_config import read_or_synthesize_mesh_config
            from maxim.peer.drain_routing import (
                build_auto_drain_writer,
                build_auto_undrain_prober,
                build_drain_constraint,
            )

            mesh_cfg = read_or_synthesize_mesh_config()
            if mesh_cfg is not None:
                providers = llm_config.providers if isinstance(llm_config.providers, dict) else {}
                dc = build_drain_constraint(mesh_cfg, providers)
                if dc is not None:
                    drain_constraint = dc.is_drained
                    # C4.5: auto-drain writer shares the same URL→node mapping.
                    writer = build_auto_drain_writer(dc)
                    auto_drain_callback = writer.maybe_auto_drain
                    # C4.6: auto-undrain prober — background thread that
                    # probes auto-drained nodes and clears them when healthy.
                    prober = build_auto_undrain_prober(mesh_cfg, mesh_cfg.cluster_key)
                    prober.start()
        except ImportError:
            logger.debug("drain constraint init skipped (optional deps)", exc_info=True)
        except Exception:
            logger.warning("drain constraint init failed", exc_info=True)

        try:
            return LLMRouter(
                llm_config,
                drain_constraint=drain_constraint,
                auto_drain_callback=auto_drain_callback,
            )
        except _offline.OfflineRefusal:
            raise  # a lane refused offline is refused by name, never dropped to a fallback (#1315 item 10a)
        except Exception as e:
            logger.warning("Failed to create LLM router: %s", e)
            return None

    def _maybe_inject_cloud_fallback(self, cfg: "LaneConfig", llm_config: Any) -> Any:
        """Add a cloud fallback provider to the infer lane's LLMConfig.

        When --cloud-fallback is set, the CLI stores the resolved model name
        in MAXIM_CLOUD_FALLBACK_MODEL.  We inject it as a secondary provider
        so the router tries the primary (local/self-hosted) first and falls
        back to cloud on failure, rate-limit, or timeout.
        """
        if cfg.name != "large":
            return llm_config
        fallback_model = os.environ.get("MAXIM_CLOUD_FALLBACK_MODEL", "").strip()
        if not fallback_model:
            return llm_config

        try:
            from maxim.models.language.config import get_profile, open_for_cloud
        except Exception:
            return llm_config

        profile_data = get_profile(fallback_model) or {}
        if not profile_data.get("cloud"):
            return llm_config

        backend_type = profile_data.get("backend", "anthropic")
        api_key_env = profile_data.get("api_key_env", "ANTHROPIC_API_KEY")
        n_ctx = profile_data.get("n_ctx", 200000)

        # Build providers dict — ensure local provider exists first
        providers = dict(llm_config.providers or {})
        if not providers:
            providers["local"] = _profile_provider_entry(
                llm_config, {"type": llm_config.backend, "model": llm_config.model, "n_ctx": llm_config.n_ctx}
            )
        providers["cloud-fallback"] = {
            "type": backend_type,
            "model": fallback_model,
            "api_key_env": api_key_env,
            "n_ctx": n_ctx,
        }
        # an OpenAI-compatible cloud profile names its endpoint; without it the SDK default
        if profile_data.get("base_url"):
            providers["cloud-fallback"]["base_url"] = profile_data["base_url"]

        # Append cloud-fallback to priority (after primary)
        routing = dict(llm_config.routing or {})
        priority = list(routing.get("provider_priority", list(providers.keys())))
        if "cloud-fallback" not in priority:
            priority.append("cloud-fallback")
        routing["provider_priority"] = priority

        return open_for_cloud(dataclasses.replace(llm_config, providers=providers, routing=routing))

    def _build_remote_backend(
        self, cfg: LaneConfig, primary: ProviderPlacement | None = None, kind: str | None = None
    ) -> Any | None:
        """Construct an OpenAI-compatible remote backend via LLMRouter.

        Wraps _OpenAIBackend in an LLMRouter so downstream consumers get the
        same interface as local lanes (warmup, complete_with_usage, etc.).

        Self-hosted targets (llama-cpp-server, Ollama, vLLM on private IP)
        skip the cloud_enabled requirement. Cloud providers (Anthropic, OpenAI)
        require cloud_enabled=True and count against MAXIM_MAX_CLOUD_LANES.

        Phase 3: ``base_url`` / ``model`` / ``api_key`` / ``timeout_s`` are
        compiled from the resolved ``primary`` placement — for a derived
        placement these equal the legacy ``remote_*`` fields. ``kind`` is the
        pre-resolved classification threaded from ``_build_backend`` (avoids a
        re-run of the ``_is_cloud_url`` DNS probe). Both are optional for
        standalone/test callers, who get fresh derivations.
        """
        try:
            from maxim.models.language.config import (
                load_llm_config,
                open_for_cloud,
                saved_llm_profile,
                with_cloud_settings,
            )
            from maxim.models.language.router import LLMRouter
        except Exception as e:
            logger.warning("LLM modules not available for remote lane %s: %s", cfg.name, e)
            return None

        if primary is None:
            primary = primary_placement(cfg, peer_owned=self._peer_owned)
        if kind is None:
            kind = self._classify(cfg)
        try:
            # The build's profile (#1538): the lane's prompt format, stop tokens, sampling and fallback window are the
            # model's it serves, not the session's. The GPU-less default is for a model that runs here: a leader gets
            # neither its name nor its context window.
            unpinned = _serves_cpu_default(self.profile_override)
            base = load_llm_config(profile_override=saved_llm_profile() if unpinned else self.profile_override)
        except Exception as e:
            logger.warning("Failed to load LLM config for remote lane %s: %s", cfg.name, e)
            return None

        # Compile the connection from the resolved placement; for a derived
        # placement these mirror the legacy remote_* fields exactly.
        remote_url = primary.url if primary else cfg.remote_url
        remote_api_key = primary.api_key if primary else cfg.remote_api_key
        remote_model = (primary.model if primary else None) or cfg.remote_model or cfg.model_profile or base.model
        remote_timeout_s = primary.timeout_s if primary else cfg.remote_timeout_s

        provider_key = f"lane-{cfg.name}"
        # The resolved key rides on the provider entry and never reaches the process env (#1314 for our own server,
        # #1371 for every lane): no earlier value of an env var can beat a key rotated in config since, and child
        # processes do not inherit it. The operator's override is MAXIM_LANE_<TIER>_REMOTE_API_KEY, which the
        # resolution of remote_api_key already honours; the old internal MAXIM_LANE_<TIER>_API_KEY is not read.
        lane_key = remote_api_key or "not-needed"
        _warn_ignored_key_env(f"MAXIM_LANE_{cfg.name.upper()}_API_KEY", lane_key, f"lanes.{cfg.name}")

        providers = dict(base.providers or {})
        # Plan 3 R2.5: dispatch to _MaximPeerBackend for self-hosted
        # lanes, keep _OpenAIBackend for cloud. The "type" field drives
        # LLMRouter._get_backend_for_provider's branch selection.
        backend_type = _classify_backend(kind)
        provider_entry: dict[str, Any] = {
            "type": backend_type,
            "base_url": remote_url,
            "api_key": lane_key,
            RESOLVED_KEY_MARKER: True,  # the backend sends this key, never an env var (#1371)
            "model": remote_model,
            "allow_local_endpoints": (kind == "self-hosted"),
            # Peer-tunnel URLs resolve to Cloudflare IPs (classified as cloud)
            # but actually serve a self-hosted model with no metered pricing.
            # Skip the cost-estimation gate that would reject the provider
            # when no pricing entry exists for the model name.
            "pricing_required": False,
        }
        # llm_timeout_scalability.md Stage 2: thread per-tier timeout_s
        # into the provider config. Both backends (_MaximPeerBackend
        # _get_timeout_policy, _OpenAIBackend _get_timeout) already read
        # cfg.get("timeout_s", <default>) — populating the key here makes
        # the operator's per-tier override flow naturally to the read
        # site without backend-side wiring changes.
        if remote_timeout_s is not None:
            provider_entry["timeout_s"] = float(remote_timeout_s)
        # n_ctx leg 3: declare the SERVED context on the provider entry when
        # it is actually known (auto-spawn stamps LaneConfig.served_n_ctx with
        # the value it launched the server with). The llm_worker budget clamp
        # reads the smallest declared positive provider n_ctx, so this makes
        # the budgeter track the real server window from first spawn. Do NOT
        # fall back to cfg.n_ctx here — that is a LOCAL hardware estimate
        # (detect_tiers), meaningless for a remote peer's server, and a wrong
        # declaration silently distorts the min-clamp.
        # Belt-and-suspenders on top of the auto-spawn placement guard: the
        # stamp describes the server at cfg.remote_url — honor it only when
        # that IS the primary being compiled (a placement primary pointing
        # elsewhere must not inherit a local spawn's declaration).
        _served = int(cfg.served_n_ctx or 0)
        if _served > 0 and primary is not None and primary.url != cfg.remote_url:
            _served = 0
        if _served > 0:
            provider_entry["n_ctx"] = _served
        providers[provider_key] = provider_entry

        # Ensure the lane provider appears in routing.provider_priority so
        # _provider_order() doesn't silently exclude it when the user's
        # llm.json defines an explicit priority list.
        routing = dict(base.routing or {})
        priority = list(routing.get("provider_priority", []))
        if provider_key not in priority:
            priority.insert(0, provider_key)
        routing["provider_priority"] = priority

        try:
            remote_cfg = dataclasses.replace(
                base,
                enabled=True,
                backend="openai",
                model=remote_model,
                providers=providers,
                routing=routing,
                # n_ctx leg 3: router.n_ctx reads cfg.n_ctx directly (the
                # budgeter's belief). When the served window is known, it
                # overrides the profile default; otherwise keep base.n_ctx.
                # Side effect: providers in this lane WITHOUT a declared
                # n_ctx (e.g. a PEER tail entry) now fall back to the served
                # value in context_window_routing instead of the profile
                # default — consistent with the leg-1 min-clamp trade (the
                # long-context window is unreachable by construction).
                n_ctx=(_served if _served > 0 else base.n_ctx),
                # Self-hosted is not cloud; cloud lanes still require cloud_enabled.
            )
            if kind == "cloud":
                # A peer lane is always on; a cloud one obeys the operator's off-switches (#2043).
                remote_cfg = open_for_cloud(dataclasses.replace(remote_cfg, enabled=base.enabled))
        except Exception as e:
            logger.warning("Failed to build remote lane config for %s: %s", cfg.name, e)
            return None

        # Phase 3c: a remote PRIMARY can carry a placement tail (e.g.
        # [PEER, CLOUD-fallback]); append the tail as fallback providers after
        # the primary in provider_priority. Empty tail (derived placements) →
        # no-op.
        if cfg.placement:
            remote_cfg = _inject_placement_tail(remote_cfg, cfg.placement[1:], lane_name=cfg.name, logger=logger)
        remote_cfg = with_cloud_settings(remote_cfg)

        try:
            return LLMRouter(remote_cfg)
        except _offline.OfflineRefusal:
            raise  # as in _build_local_backend: refused by name, never dropped
        except Exception as e:
            logger.warning("Failed to create remote LLM router for %s: %s", cfg.name, e)
            return None


def _config_placement_to_runtime(entry: Any, *, where: str) -> ProviderPlacement:
    """Resolve one declarative ``LaneTierPlacement`` into a runtime
    ``ProviderPlacement``: ``origin`` str → :class:`Origin`, ``api_key_ref`` →
    resolved ``api_key``, coherence re-checked (belt-and-suspenders — the loader
    already validated it). See lane_capability_placement_split.md Phase 3c.
    """
    from maxim.runtime.config_loader import resolve_api_key_ref
    from maxim.runtime.worker_pool import validate_placement_coherence

    p = ProviderPlacement(
        origin=Origin(entry.origin),
        model=entry.model,
        url=entry.url,
        api_key=resolve_api_key_ref(entry.api_key_ref),
        timeout_s=entry.timeout_s,
        extra=dict(entry.extra),
    )
    validate_placement_coherence(p, where=where)
    return p


def _warn_cloud_over_leader(log: Any | None, *, profile: str | None, capabilities: Any | None = None) -> None:
    """Say that a saved cloud model can be used instead of the configured leader, unless the caller named the model of
    this build. The rule is ``leader_report.cloud_model_over_leader``."""
    from maxim.runtime.config_loader import get_config
    from maxim.runtime.leader_report import cloud_report

    if profile:
        return
    config = get_config()  # one that does not load refuses the build (D1), never a build without this warning
    found = cloud_report(config, capabilities)
    if found is not None:
        (log or logging.getLogger(__name__)).warning(
            "Lane 'large' can send text to a cloud provider (%s) instead of the configured leader: %s names that "
            "cloud model. If you meant to use only the leader, %s",
            found.model,
            found.named_in,
            found.fix,
        )


def _apply_config_placements(
    lane_configs: dict[str, Any], logger: Any | None, *, derived_at: int | None = None
) -> dict[str, Any]:
    """Set ``LaneConfig.placement`` from ``config.json::lanes.<tier>.placement``.

    The declarative BASE for the placement axis (Phase 3c). Only tiers with a
    non-empty config placement are touched; everything else keeps ``placement
    == ()`` and derives from the legacy fields (unchanged behavior). An explicit
    config placement opts the tier out of auto-spawn / legacy-field derivation —
    it is the operator's authoritative choice (CLI flags still edit it on top).
    """
    try:
        # Cached singleton (review fold): avoid a second uncached disk read +
        # JSON re-parse during router build. get_config() reuses the load that
        # _apply_lane_config_to_env already performed.
        from maxim.runtime.config_loader import get_config

        cfg = get_config()
    except Exception as e:
        if logger is not None:
            logger.debug("config.json placement read skipped: %s", e)
        return lane_configs

    lanes = getattr(cfg, "lanes", None)
    if lanes is None:
        return lane_configs

    out = dict(lane_configs)
    cloud_primary_count = 0
    for tier in ("large", "medium", "small"):
        tier_cfg = getattr(lanes, tier, None)
        if tier_cfg is None or not getattr(tier_cfg, "placement", ()):
            continue
        try:
            placement = tuple(
                _config_placement_to_runtime(e, where=f"config.json: lanes.{tier}.placement[{i}]")
                for i, e in enumerate(tier_cfg.placement)
            )
        except Exception as e:
            if logger is not None:
                logger.warning("Lane '%s' config placement skipped (resolve failed): %s", tier, e)
            continue
        existing = out.get(tier)
        if existing is None:
            existing = LaneConfig(name=tier, max_workers=1, requires_gpu=False)
        out[tier] = dataclasses.replace(existing, placement=placement)
        # A CLOUD *primary* consumes a MAX_CLOUD_LANES slot (placement_kind keys
        # off placement[0]); a cloud *fallback* does not, nor does a tier no consumer builds (#1781).
        if placement[0].origin is Origin.CLOUD and tier in SERVED_LANE_TIERS:
            cloud_primary_count += 1
        if logger is not None:
            origins = ", ".join(p.origin.value for p in placement)
            logger.info("Lane '%s' placement from config.json: [%s]", tier, origins)

    # Review fold: writing a CLOUD placement in config.json IS an explicit cloud
    # opt-in, so raise the cloud-lane cap to cover it (bump-if-lower, mirroring
    # cli_utils' --cloud-lane handling). Without this, the canonical declarative
    # way to express a cloud lane hits BackendGateError(cap=0) at first dispatch
    # with no guidance.
    if cloud_primary_count > 0:
        try:
            current = int(os.environ.get("MAXIM_MAX_CLOUD_LANES", "0"))
        except ValueError:
            current = 0
        if current < cloud_primary_count:
            # Recorded (#1411): a later config write without the CLOUD placement restores the cap it raised.
            _project_env_if_current(
                "MAXIM_MAX_CLOUD_LANES", str(cloud_primary_count), derived_at=derived_at, overwrite=True
            )
            if logger is not None:
                logger.info(
                    "Raised MAXIM_MAX_CLOUD_LANES to %d to admit config.json CLOUD placement(s)",
                    cloud_primary_count,
                )
    return out


def _placement_provider_api_key_env(key: str) -> str:
    """Per-fallback-provider api-key env var name (since #1371 read only for a keyless url-CLOUD placement)."""
    return f"MAXIM_PLACEMENT_{key.upper().replace('-', '_')}_API_KEY"


_ignored_key_env_warned: set[str] = set()


def _warn_ignored_key_env(name: str, key_in_use: str, where: str) -> None:
    """One WARNING per process when ``name``, an internal key variable the build no longer reads (#1371), holds a
    value other than the key in use: an export from before #1371, or a value a child inherited from an older maxim
    parent. Names only, never a value. The operator's override is ``MAXIM_LANE_<TIER>_REMOTE_API_KEY`` (or the
    placement's ``api_key_ref``), which the key in use already honours."""
    value = os.environ.get(name)
    if not value or value == key_in_use or name in _ignored_key_env_warned:
        return
    _ignored_key_env_warned.add(name)
    tier = name.removeprefix("MAXIM_LANE_").removesuffix("_API_KEY") if name.startswith("MAXIM_LANE_") else ""
    override = f"MAXIM_LANE_{tier}_REMOTE_API_KEY" if tier else "the placement's api_key_ref"
    logger.warning(
        "%s is set but no longer used (#1371): %s sends the key resolved from config. To override it, set %s.",
        name,
        where,
        override,
    )


def _reset_ignored_key_env_warnings() -> None:
    """Test hook: forget which internal key variables were warned about."""
    _ignored_key_env_warned.clear()


# Review fold: one-shot deprecation INFO for the --cloud-lane / --cloud-fallback
# CLI aliases (now re-expressed as placement edits, kept working through 1.x,
# drop in 1.2). Mirrors config_unification's `_warned_envs` once-per-startup set.
_warned_cloud_flag_deprecation: set[str] = set()


def _warn_cloud_flag_deprecated(flag: str, logger: Any | None) -> None:
    if logger is None or flag in _warned_cloud_flag_deprecation:
        return
    _warned_cloud_flag_deprecation.add(flag)
    logger.info(
        "%s is deprecated (kept working through 1.x, removed in 1.2) — it is now "
        "re-expressed as a placement edit. Prefer the declarative "
        "config.json::lanes.<tier>.placement to express capability × placement.",
        flag,
    )


def _profile_provider_entry(llm_config: Any, entry: dict[str, Any]) -> dict[str, Any]:
    """``entry`` (the profile's own provider, made explicit so a fallback can be added after it) plus the profile's
    endpoint and key fields. An explicit provider entry never inherits the top-level LLMConfig's base_url or key
    (``models/language/types.py::profile_field``), so the entry that stands for the profile must carry them."""
    out = dict(entry)
    for field_name in ("base_url", "api_key_env", "api_key"):
        value = getattr(llm_config, field_name, "") or ""
        if value:
            out[field_name] = value
    return out


def _placement_entry_to_provider(entry: ProviderPlacement, key: str) -> tuple[dict[str, Any] | None, bool]:
    """Compile one (non-primary) placement entry into an LLMRouter provider dict.

    Returns ``(provider_dict, is_cloud)``; ``(None, False)`` if the entry can't
    be compiled (logged + skipped by the caller). This is the per-entry mapper
    the tail-injection unification rides on (lane_capability_placement_split.md
    Phase 3c). Origin semantics:

    - ``PEER`` → ``_MaximPeerBackend`` (self-hosted URL; not cloud).
    - ``CLOUD`` with ``url`` → ``_OpenAIBackend`` (openai-compatible base_url).
    - ``CLOUD`` with a model that is a cloud *profile* (``_BUILTIN_PROFILES``) →
      that profile's backend (anthropic/openai) + api_key_env — the path that
      makes ``--cloud-fallback claude-sonnet`` pick the Anthropic backend.
    - ``LOCAL`` → resolve the profile via ``load_llm_config`` into a llama-cpp /
      transformers provider entry (model_path/n_ctx from the profile).
    """
    # The resolved key rides on the entry and never reaches the process env (#1371, as for a lane): an earlier value
    # of MAXIM_PLACEMENT_<KEY>_API_KEY must not beat a key rotated in config, and children must not inherit it.
    if entry.origin is Origin.PEER:
        peer_key = entry.api_key or "not-needed"
        _warn_ignored_key_env(_placement_provider_api_key_env(key), peer_key, f"placement {key}")
        prov: dict[str, Any] = {
            "type": "maxim_peer",
            "base_url": entry.url,
            "api_key": peer_key,
            RESOLVED_KEY_MARKER: True,
            "model": entry.model,
            "allow_local_endpoints": True,
            "pricing_required": False,
        }
        if entry.timeout_s is not None:
            prov["timeout_s"] = float(entry.timeout_s)
        return prov, False

    if entry.origin is Origin.CLOUD:
        if entry.url:
            api_key_env = _placement_provider_api_key_env(key)
            prov = {
                "type": "openai",
                "base_url": entry.url,
                "model": entry.model,
                "pricing_required": False,
            }
            if entry.api_key:
                _warn_ignored_key_env(api_key_env, entry.api_key, f"placement {key}")
                prov["api_key"] = entry.api_key
                prov[RESOLVED_KEY_MARKER] = True  # the backend sends this key (#1371)
            else:
                prov["api_key_env"] = api_key_env  # keyless: as before, the backend's own fallbacks
            if entry.timeout_s is not None:
                prov["timeout_s"] = float(entry.timeout_s)
            return prov, True
        # cloud profile (claude-sonnet, gpt-4o, …): use the profile's backend.
        # Normalize the alias to its canonical profile key first
        # (``claude-sonnet`` → ``claude-sonnet-4-6``), mirroring how cli_utils
        # resolves --cloud-fallback before storing the model name.
        try:
            from maxim.models.language.config import get_profile, normalize_llm_profile
        except Exception:
            return None, False
        resolved_model = normalize_llm_profile(entry.model or "")
        profile = get_profile(resolved_model) or {}
        if not profile.get("cloud"):
            return None, False
        api_key_env = profile.get("api_key_env", "ANTHROPIC_API_KEY")
        # Carry the placement's resolved key in the PROVIDER ENTRY (backends
        # prefer env, then the entry's ``api_key``) instead of mutating
        # os.environ — a setdefault'd key made re-keyed setup unrecoverable
        # in-process (post-merge review Exec #3). An explicit
        # ``export ANTHROPIC_API_KEY`` still wins at the backend.
        prov = {
            "type": profile.get("backend", "anthropic"),
            "model": resolved_model,
            "api_key_env": api_key_env,
            "n_ctx": profile.get("n_ctx", 200000),
        }
        if profile.get("base_url"):  # an OpenAI-compatible cloud profile names its endpoint; without it the SDK default
            prov["base_url"] = profile["base_url"]
        if entry.api_key:
            prov["api_key"] = entry.api_key
        if entry.timeout_s is not None:
            prov["timeout_s"] = float(entry.timeout_s)
        return prov, True

    # LOCAL fallback: resolve the profile to a concrete local provider entry.
    try:
        from maxim.models.language.config import fallback_provider_entry, load_llm_config

        lc = load_llm_config(profile_override=entry.model)
    except Exception:
        return None, False
    prov = fallback_provider_entry(lc)
    if entry.timeout_s is not None:
        prov["timeout_s"] = float(entry.timeout_s)
    return prov, False


def _inject_placement_tail(
    llm_config: Any, tail: tuple[ProviderPlacement, ...], *, lane_name: str, logger: Any | None
) -> Any:
    """Append each tail placement entry as a fallback provider, in order.

    Generalizes ``_maybe_inject_cloud_fallback`` from the single env-driven
    cloud-fallback to an arbitrary ordered placement tail — the multi-element
    "ride on LLMRouter's provider_priority" unification. The primary backend is
    already built into ``llm_config``; this adds the fallback providers after it
    in ``routing.provider_priority`` so the router fails over in placement order.
    Returns ``llm_config`` unchanged when ``tail`` is empty.

    ``lane_name`` qualifies each fallback provider's api-key env var so two
    tiers' credentialed fallbacks at the same tail index don't collide on one
    ``MAXIM_PLACEMENT_*`` name. Since #1371 that name is read only for a keyless url-CLOUD placement; a keyed
    one carries its resolved key on its provider entry, as the primary remote path does.
    """
    if not tail:
        return llm_config
    providers = dict(getattr(llm_config, "providers", None) or {})
    if not providers:
        providers["primary"] = _profile_provider_entry(
            llm_config,
            {
                "type": llm_config.backend,
                "model": llm_config.model,
                "model_path": getattr(llm_config, "model_path", ""),
                "n_ctx": llm_config.n_ctx,
            },
        )
    routing = dict(getattr(llm_config, "routing", None) or {})
    priority = list(routing.get("provider_priority", list(providers.keys())))
    any_cloud = False
    for i, entry in enumerate(tail):
        key = f"{lane_name}-placement-fallback-{i + 1}"
        prov, is_cloud = _placement_entry_to_provider(entry, key)
        if prov is None:
            if logger is not None:
                logger.warning(
                    "Placement fallback #%d (origin=%s) could not be compiled — skipped", i + 1, entry.origin
                )
            continue
        providers[key] = prov
        if key not in priority:
            priority.append(key)
        any_cloud = any_cloud or is_cloud
    routing["provider_priority"] = priority
    from maxim.models.language.config import open_for_cloud

    compiled = dataclasses.replace(llm_config, providers=providers, routing=routing)
    return open_for_cloud(compiled) if any_cloud else compiled


def _refuse_unserved_cloud_lane_env() -> None:
    """Raise ``CloudLaneUnserved`` for a set ``MAXIM_CLOUD_LANE_<TIER>_MODEL`` whose tier no consumer resolves (#1781).

    Any ``<TIER>`` outside ``SERVED_LANE_TIERS`` counts (medium, small, or a removed name): none of them is applied to
    a lane a call uses, so honouring the variable silently would be the bug the flag's refusal closes. It is
    ``build_primary_router``'s first statement, before anything spawns, writes a pin marker or projects env."""
    from maxim.exceptions import CloudLaneUnserved

    prefix, suffix = "MAXIM_CLOUD_LANE_", "_MODEL"
    for name in sorted(os.environ):
        if not (name.startswith(prefix) and name.endswith(suffix)) or not os.environ[name].strip():
            continue
        tier = name[len(prefix) : -len(suffix)].lower()
        if tier and tier not in SERVED_LANE_TIERS:
            raise CloudLaneUnserved(tier, source=name)


def _apply_cloud_cli_overrides(
    lane_configs: dict[str, Any],
    logger: Any | None,
) -> dict[str, Any]:
    """Re-express ``--cloud-lane`` (``MAXIM_CLOUD_LANE_<TIER>_MODEL``) as a
    placement edit (Phase 3c).

    PREPENDS a CLOUD placement entry as the tier's PRIMARY, on top of any
    config.json/derived placement base (CLI > config). For a tier with no prior
    explicit placement this yields ``[CLOUD]`` — cloud-only, the legacy
    ``--cloud-lane`` behavior; on top of a config placement it makes cloud the
    primary and keeps the rest as fallback. Legacy ``remote_*`` / ``model_profile``
    fields are cleared so the placement is unambiguous. ``MAXIM_CLOUD_LANE_*``
    stays a deprecated-but-working alias through 1.x. The model name is already
    normalized to its canonical cloud-profile key by ``cli_utils``.

    The env alias for a tier outside ``SERVED_LANE_TIERS`` was refused already, as the build's first statement
    (:func:`_refuse_unserved_cloud_lane_env`, #1781); ``cli_utils`` refuses the flag itself at parse time.
    """
    out = dict(lane_configs)
    for lane_name, cfg in list(out.items()):
        cloud_model = os.environ.get(f"MAXIM_CLOUD_LANE_{lane_name.upper()}_MODEL", "").strip()
        if not cloud_model:
            continue
        try:
            from maxim.models.language.config import get_profile
        except Exception:
            continue
        if not (get_profile(cloud_model) or {}).get("cloud"):
            if logger is not None:
                logger.warning(
                    "MAXIM_CLOUD_LANE_%s_MODEL=%s is not a cloud profile — ignoring",
                    lane_name.upper(),
                    cloud_model,
                )
            continue
        _warn_cloud_flag_deprecated("--cloud-lane", logger)
        cloud_primary = ProviderPlacement(origin=Origin.CLOUD, model=cloud_model)
        existing = tuple(cfg.placement)
        out[lane_name] = dataclasses.replace(
            cfg,
            placement=(cloud_primary,) + existing,
            model_profile=None,
            remote_url=None,
            remote_model=None,
            remote_api_key=None,
        )
        if logger is not None:
            logger.info("Lane '%s' --cloud-lane → CLOUD placement primary: %s", lane_name, cloud_model)
    return out


def _apply_cloud_fallback_override(
    lane_configs: dict[str, Any],
    logger: Any | None,
    peer_owned: bool,
) -> dict[str, Any]:
    """Re-express ``--cloud-fallback`` (``MAXIM_CLOUD_FALLBACK_MODEL``) as an
    APPENDED CLOUD placement on the large tier (Phase 3c).

    Materializes the current primary (explicit config placement, or the derived
    1-element placement from the legacy fields) so the cloud model becomes a
    FALLBACK *after* it — i.e. ``[<primary>, CLOUD-fallback]`` → the
    multi-element tail-injection compile builds "local primary → cloud
    fallback" as one ordered list. This is the unification that subsumes the
    old env-driven ``_maybe_inject_cloud_fallback`` injection; because placement
    is now set, the build takes the tail-injection path (not the legacy env
    path), so the cloud provider is added exactly once. Deprecated-but-working
    alias through 1.x; model name already normalized by ``cli_utils``.
    """
    model = os.environ.get("MAXIM_CLOUD_FALLBACK_MODEL", "").strip()
    if not model:
        return lane_configs
    try:
        from maxim.models.language.config import get_profile
    except Exception:
        return lane_configs
    if not (get_profile(model) or {}).get("cloud"):
        if logger is not None:
            logger.warning("MAXIM_CLOUD_FALLBACK_MODEL=%s is not a cloud profile — ignoring", model)
        return lane_configs
    _warn_cloud_flag_deprecated("--cloud-fallback", logger)

    out = dict(lane_configs)
    cfg = out.get("large")
    if cfg is None:
        return lane_configs
    base = tuple(cfg.placement) if cfg.placement else derive_placement(cfg, peer_owned=peer_owned)
    if not base:
        # Nothing to fall back FROM (no primary) — skip rather than make cloud
        # the silent primary.
        if logger is not None:
            logger.warning("--cloud-fallback ignored: large lane has no primary to fall back from")
        return lane_configs
    fallback = ProviderPlacement(origin=Origin.CLOUD, model=model)
    out["large"] = dataclasses.replace(cfg, placement=base + (fallback,))
    if logger is not None:
        logger.info("Lane 'large' --cloud-fallback → appended CLOUD placement: %s", model)
    return out


def _ensure_lane_profiles_available(
    lane_configs: dict[str, Any],
    capabilities: Any | None,
    logger: Any | None,
    *,
    profile: str | None = None,
    declined_out: set[str] | None = None,
    interactive: Literal[False] | None = None,
    large_declined_out: set[str] | None = None,
) -> dict[str, Any]:
    """Make sure each served local lane's GGUF is on disk; auto-download if missing.

    For each lane a consumer resolves (``config_loader.SERVED_LANE_TIERS``, the large lane today, #1781) that runs
    locally (no ``remote_url``, profile is a llama_cpp profile), call :func:`maxim.models.download.ensure_available`.
    Every other lane is left as it is: nothing loads its model, so it is never checked, asked about or downloaded.
    On failure, re-walk the tier table with the missing profile filtered
    out so we land on the next-smaller model the user already has, rather
    than failing startup with a cryptic load error.

    ``profile`` is the build's own (``build_primary_router(profile=)``, normalized there). When it is the lane profile
    that stays missing, the caller named that model, so the build refuses, typed (``LocalModelUnavailable``), rather
    than re-walk to another model (owner decision OD2, #1396 bullet 2). Each profile that stays missing is added to
    ``declined_out``, so a later check in the same build does not ask again; the large lane's (the router the build
    returns) also to ``large_declined_out``.

    The gate asks only as :func:`maxim.models.download.consent_interactive` allows: on the main thread, unless the
    caller passes ``interactive=False`` (#1658: it asked on any thread, so a console talk request sat on the server's
    stdin).

    Offline (#1315 item 10b, owner decision V25): a pinned profile, the build's own ``profile`` or one the operator
    pinned (:func:`_profile_is_pinned`), is refused by name (``ensure_available`` raises ``OfflineRefusal`` before any
    consent prompt); an auto-detected one is never downloaded and re-walks straight away, recorded as degraded with the
    model the lane runs instead.

    No-op for cloud lanes, remote lanes, and lanes with no profile.
    """
    from maxim.models.download import consent_interactive
    from maxim.models.language.types import LocalModelUnavailable

    asks = consent_interactive(interactive)  # resolved on the calling thread, before any lane is looked at
    try:
        from maxim.models.download import ensure_available, llm_models
        from maxim.models.language.config import get_profile
        from maxim.runtime.lane_models import detect_tiers
    except Exception as e:
        if logger is not None:
            logger.debug("ensure_available unavailable, skipping preflight: %s", e)
        return lane_configs

    out = dict(lane_configs)
    re_walked = False
    excluded: set[str] = set()

    for lane_name, cfg in list(out.items()):
        # A lane no consumer builds has nothing to ready (#1781); a remote lane has no file here.
        if lane_name not in SERVED_LANE_TIERS or cfg.remote_url:
            continue
        # Its own name: ``profile`` is the build's, which the re-walk below is handed (#1396 bullet 2; the loop used
        # to reassign it, so the re-walk was handed the very lane profile just declined).
        lane_profile = cfg.model_profile
        if not lane_profile:
            continue
        # Skip cloud profiles outright — they have no GGUF.
        profile_data = get_profile(lane_profile) or {}
        if profile_data.get("cloud"):
            continue
        # Skip profiles that aren't in our download registry. They're either
        # custom user profiles (handled out-of-band) or non-llama_cpp
        # backends like transformers (HF auto-downloads on first use).
        if lane_profile not in llm_models():
            continue
        if _profile_has_local_file(lane_profile):
            continue

        if logger is not None:
            logger.info(
                "Lane '%s' profile '%s' missing on disk — running ensure_available",
                lane_name,
                lane_profile,
            )
        # Offline (owner decision V25): a pinned profile (the build's own, #1538, or the operator's) refuses by name
        # inside ensure_available; an auto-detected one skips a download that cannot happen and re-walks to a model
        # on disk, said as degraded.
        pinned = lane_profile == profile or _profile_is_pinned(lane_profile, lane_name)
        auto_offline = _offline.is_offline() and not pinned
        ok = False if auto_offline else ensure_available(lane_profile, interactive=asks, logger=logger)
        if ok:
            continue
        if declined_out is not None:
            declined_out.add(lane_profile)
        if large_declined_out is not None and lane_name == "large":
            large_declined_out.add(lane_profile)
        if profile is not None and lane_profile == profile:
            raise LocalModelUnavailable(profile)  # the caller named it: no re-walk to another model (OD2)

        # Download refused / failed / declined — re-walk the tier table
        # with this profile filtered out so we land on a smaller model
        # the user already has. Only re-walk once per build call to keep
        # the cost bounded.
        excluded.add(lane_profile)
        if re_walked or capabilities is None:
            # Already re-walked once or we have no caps to walk against —
            # just clear the broken profile so downstream lane assembly
            # falls back to its own defaults.
            out[lane_name] = dataclasses.replace(cfg, model_profile=None)
            if auto_offline:
                _offline.mark_degraded(
                    "lanes.model_profile", f"{lane_profile} is not on disk; lane {lane_name} has no model on disk"
                )
            continue
        try:
            new_tiers = detect_tiers(
                capabilities,
                profile_available=lambda p, _excl=excluded: _profile_has_local_file(p) and p not in _excl,
                profile=profile,  # the build's (#1538)
            )
        except Exception as e:
            if logger is not None:
                logger.warning("Tier re-walk after failed download failed: %s", e)
            out[lane_name] = dataclasses.replace(cfg, model_profile=None)
            if auto_offline:
                _offline.mark_degraded(
                    "lanes.model_profile", f"{lane_profile} is not on disk; lane {lane_name} has no model on disk"
                )
            continue
        re_walked = True
        # Replace lanes with their re-walked counterparts. We deliberately
        # only carry over fields that the re-walk knows about — preserving
        # remote_url overrides etc. that came from upstream stages.
        for new_name, new_cfg in new_tiers.items():
            existing = out.get(new_name)
            if existing is None:
                out[new_name] = new_cfg
                continue
            if new_name != lane_name:
                # Only the lane whose model is missing is re-picked. Another lane keeps what the stages above gave it:
                # an llm.json tier override or a MAXIM_LANE_* setting is not undone by a different lane's miss (#1601).
                continue
            out[new_name] = dataclasses.replace(
                existing,
                model_profile=new_cfg.model_profile,
                device=new_cfg.device,
                n_gpu_layers=new_cfg.n_gpu_layers,
                n_ctx=new_cfg.n_ctx,
                kv_quant_mode=new_cfg.kv_quant_mode,
                requires_gpu=new_cfg.requires_gpu,
            )
        if auto_offline:
            substitute = getattr(out.get(lane_name), "model_profile", None)
            # The report's offline block is a claim (V27): a re-walk that hands back the missing profile, one that is
            # not on disk either, or none, gave the lane no model, and the record says so (delta rounds 7 and 8).
            runs = substitute and substitute != lane_profile and _profile_has_local_file(substitute)
            ran = f"runs {substitute}" if runs else "has no model on disk"
            _offline.mark_degraded("lanes.model_profile", f"{lane_profile} is not on disk; lane {lane_name} {ran}")

    return out


def _profile_is_pinned(profile: str, lane_name: str) -> bool:
    """Whether the operator chose ``profile`` for ``lane_name``, not tier detection: offline a pinned profile is never
    swapped (owner decisions V25, V28). Pinned: ``--llm`` / ``MAXIM_LLM_PROFILE`` or ``llm.profile`` in config.json
    (``resolve_setting`` reads both), or the lane's own ``model_profile`` in llm.json ``tiers``. Maxim's GPU-less
    default, which the CPU fallbacks export as MAXIM_LLM_PROFILE, reads as pinned too: on a GPU-less box the served
    model comes from ``load_llm_config``, whose only input for it is that env value, so offline a missing default
    refuses by name rather than swapping (owner decision V31, fail closed; the redesign is #1737)."""
    from maxim.models.language.config import llm_json_routing_sections
    from maxim.runtime.config_loader import resolve_setting

    # A malformed tiers section raises (#1601): the router build has already refused it on its own path.
    tiers, _functions = llm_json_routing_sections()
    override = tiers.get(lane_name)
    if isinstance(override, dict) and override.get("model_profile") == profile:
        return True
    try:
        value, source = resolve_setting("llm.profile")
    except Exception as e:  # an unreadable config pins nothing here; the router build reports it on its own path
        logger.debug("llm.profile unresolved while checking a pin: %s", e)
        return False
    return source != "default" and value == profile


def _apply_local_llm_override(
    lane_configs: dict[str, Any],
    logger: Any | None,
    *,
    profile: str | None = None,
) -> dict[str, Any]:
    """Clear the large lane's remote_url when --llm names a local profile.

    When a user passes ``--llm mistral-7b`` on the command line, they
    expect that model to run **on this machine**. If peer config is
    also active (``~/.config/maxim/peer.yml`` exists), the old
    "reconcile" block in build_primary_router would rewrite this into
    "ask the leader for mistral-7b" — which the leader ignores because
    it has whatever model IS loaded, regardless of the name in the
    request. The user's explicit CLI flag was silently translated
    into something that didn't match their intent.

    This helper is the counterpart to ``_apply_cloud_cli_overrides``.
    It runs AFTER env overrides + cloud overrides so:

    - Cloud profiles land via ``_apply_cloud_cli_overrides`` and exit
      that function without touching remote_url semantics here.
    - Local profiles named via ``--llm`` reach this function and
      clear the large lane's remote fields, forcing the auto-spawn
      path (or the local backend) to serve the requested model.
    - If ``MAXIM_LLM_PROFILE`` is unset and the build was handed no
      ``profile`` (#1538), this function is a no-op —
      peer config's remote_url stays intact and routing is unchanged.

    Precedence (all three scenarios now resolve correctly):

    +---------------------------+-------------------------------------+
    | User config               | Outcome                             |
    +===========================+=====================================+
    | ``--llm <local>``         | Local wins. remote_url cleared.     |
    | + peer config             | Large lane spawns locally.          |
    +---------------------------+-------------------------------------+
    | ``--llm <cloud>``         | Cloud wins (handled upstream by     |
    | + peer config             | ``_apply_cloud_cli_overrides``).    |
    +---------------------------+-------------------------------------+
    | No ``--llm``, peer config | Peer wins (unchanged behavior).     |
    +---------------------------+-------------------------------------+
    | No ``--llm``, no GPU      | Peer wins, or the cloud model. The  |
    | + peer config or a saved  | GPU-less default serves only if the |
    | cloud placement           | leader is dropped as unreachable or |
    |                           | the cloud is switched off, offline, |
    |                           | or when both of them are saved.     |
    +---------------------------+-------------------------------------+

    Scoped to the ``large`` tier by design. Medium/small lanes do not
    have remote_url set today; if a future feature distributes them
    across machines, that routing will need its own override path
    (via the ``MAXIM_LANE_{NAME}_REMOTE_URL`` env var family).
    """
    profile_name = _build_profile(profile)
    if not profile_name:
        return lane_configs

    try:
        from maxim.models.language.config import profile_cloud_flag
    except Exception:
        return lane_configs

    # The one reading, aliases resolved: ``get_profile`` alone took a short cloud name (``claude-sonnet``) for a local
    # model and put it in front of a saved cloud placement (#2075 review).
    if profile_cloud_flag(profile_name) is True:
        # Cloud profiles are handled by _apply_cloud_cli_overrides and
        # also by the existing cloud-backend construction path. This
        # override is for LOCAL profiles only — "run this model here".
        return lane_configs

    out = dict(lane_configs)
    target_lane = "large"
    cfg = out.get(target_lane)
    if cfg is None:
        return lane_configs

    if _serves_cpu_default(profile) and _outranks_cpu_default(cfg):
        return lane_configs

    if _serves_cpu_default(profile):
        _say_what_replaced_a_saved_cloud_model(cfg, logger)

    # Phase 3c: if the lane carries an explicit placement (config.json /
    # --cloud-lane / --cloud-fallback), --llm <local> overrides its PRIMARY with
    # the local profile while KEEPING any fallback tail (so `--llm mistral
    # --cloud-fallback claude-sonnet` = local primary → cloud fallback). CLI >
    # config.
    if cfg.placement:
        local_primary = ProviderPlacement(origin=Origin.LOCAL, model=profile_name)
        new_placement = (local_primary,) + tuple(cfg.placement[1:])
        out[target_lane] = dataclasses.replace(
            cfg,
            placement=new_placement,
            remote_url=None,
            remote_model=None,
            remote_api_key=None,
        )
        if logger is not None:
            logger.info(
                "Lane 'large' --llm=%s → LOCAL placement primary (keeping %d fallback(s))",
                profile_name,
                len(cfg.placement) - 1,
            )
        return out

    if not cfg.remote_url:
        return lane_configs

    if logger is not None:
        logger.info(
            "Lane '%s' local override: --llm=%s clears remote_url=%s (local wins over peer)",
            target_lane,
            profile_name,
            cfg.remote_url,
        )

    out[target_lane] = dataclasses.replace(
        cfg,
        model_profile=profile_name,
        remote_url=None,
        remote_model=None,
        remote_api_key=None,
    )
    return out


def _build_profile(profile: str | None) -> str:
    """:func:`maxim.runtime.lane_models.build_profile`, the one resolver of the profile a build serves (#1538)."""
    from maxim.runtime.lane_models import build_profile

    return build_profile(profile)


def _setup_outranks_local(cfg: Any | None, has_remote: bool) -> bool:
    """Whether a setup goes before any local profile Maxim picks for itself (#2075): a saved
    large-lane placement in ``cfg``, or ``has_remote``, a remote URL on ANY tier (env, config.json or the peer.yml
    fallback, as the projection resolves it), or an exported large-lane URL, which the lane reads from the environment
    even while ``MAXIM_DISABLE_PEER_CONFIG`` makes ``has_remote`` False (#2087). Read by :func:`_a_saved_setup_answers` (the restore) and
    :func:`persisted_model_in_use` (what doctor reports). The Python API asks a narrower question, whether the setup
    serves the LARGE lane: :func:`large_lane_is_set_up`."""
    return bool(has_remote or (cfg is not None and cfg.lanes.large.placement) or _exported_large_url())


def _exported_large_url() -> str:
    return os.environ.get("MAXIM_LANE_LARGE_REMOTE_URL", "").strip()


def _a_saved_setup_answers(has_peer_config: bool) -> bool:
    """:func:`_setup_outranks_local` on the config this projection read, for :func:`_restore_persisted_profile`."""
    with _lane_env_lock:
        return _setup_outranks_local(_lane_env_cfg, has_peer_config)


def _restore_persisted_profile(has_peer_config: bool, logger: Any | None) -> None:
    """Restore persisted model preference (from --llm or maxim.run(model=...))
    when no explicit MAXIM_LLM_PROFILE is set for this session.

    Skip when peer config is active: the peer config means "my large-tier
    LLM lives on the leader". Restoring a persisted local profile would
    cause _apply_local_llm_override to clear the remote_url, silently
    routing everything locally instead of to the leader's GPU. The user
    can still override with an explicit --llm flag (which sets
    MAXIM_LLM_PROFILE before we get here), and _apply_local_llm_override
    will correctly clear the remote for that session.

    Called only from :func:`_apply_lane_config_to_env`, inside its lock. The restored value is state derived from
    the config of the moment, recorded like the lane projection's own writes (#1411): a box with a persisted model whose first build ran before a mesh setup would otherwise keep the local
    profile after the setup, and _apply_local_llm_override would clear the new leader URL.

    A placement saved in config.json is skipped the same way (#2075): a cloud model set up after an earlier ``--llm``
    must answer, so the remembered model does not outrank it either. ``--llm`` typed for a run still does.
    """
    if os.environ.get("MAXIM_LLM_PROFILE", "").strip() or has_peer_config:
        return
    _persisted = _read_persisted_model()
    if not _persisted:
        return
    if _a_saved_setup_answers(has_peer_config):
        if logger is not None:
            logger.info("Persisted model preference %s not restored: a large-lane placement is saved", _persisted)
        return
    _project_env("MAXIM_LLM_PROFILE", _persisted)
    if logger is not None:
        logger.info("Restored persisted model preference: %s", _persisted)


def _config_placements_read(logger_obj: Any | None) -> Any:
    """The config ``_apply_config_placements`` applies, for the restore on the ``MAXIM_DISABLE_PEER_CONFIG`` path,
    which reads none of its own: placements still apply there, so the remembered model must not outrank them
    (#2075 delta review). A config.json that does not load raises (D1): no placements is not what it says."""
    from maxim.runtime.config_loader import get_config

    del logger_obj  # nothing to warn about: a load that fails raises
    return get_config()


def persisted_model_in_use(config: Any | None = None) -> str | None:
    """The remembered ``--llm`` model when a router build would serve it, else None: none is restored when
    config.json saves the large lane's placement (#2075) or a leader URL resolves (:func:`_restore_persisted_profile`).
    Not asked here: the run's mode. In agentic mode on a GPU-less box the CPU default replaces it
    (:func:`export_cpu_default_profile`), and doctor and ``--list-models`` cannot know the next run's mode.
    For what ``maxim doctor`` and ``--list-models`` report; a ``MAXIM_LLM_PROFILE`` outranks it and is the caller's to
    check. A config.json or peer.yml that does not load is reported by its own check, so the remembered model is
    named then."""
    from maxim.exceptions import ConfigurationError
    from maxim.runtime.config_loader import load_config

    persisted = _read_persisted_model()
    if not persisted:
        return None
    try:
        cfg = config if config is not None else load_config()
        has_remote = _resolves_remote_routing(cfg)
    except (ConfigurationError, OSError) as e:
        logger.info("config.json or peer.yml not read while naming the remembered model: %s", e)
        return persisted
    return None if _setup_outranks_local(cfg, has_remote) else persisted


def _peer_config_disabled() -> bool:
    """``MAXIM_DISABLE_PEER_CONFIG`` is set: the projection routes no lane remote (no URL from env, config.json or
    peer.yml). Config placements still apply (:func:`_config_placements_read`). Read by
    :func:`_apply_lane_config_to_env_locked` and :func:`_resolves_remote_routing`."""
    from maxim._offline import truthy

    return truthy(os.environ.get("MAXIM_DISABLE_PEER_CONFIG"))


def _resolves_remote_routing(cfg: Any) -> bool:
    """What :func:`_apply_lane_config_to_env_locked` would return as ``has_remote``, read-only: False under
    ``MAXIM_DISABLE_PEER_CONFIG`` (the projection routes no lane remote then), else a remote URL on any tier (env or
    config.json) or, failing that, a peer.yml (the ``_project_peer_yml_fallback`` test). For
    :func:`persisted_model_in_use`; raises what ``read_peer_config`` raises."""
    if _peer_config_disabled():
        return False
    return bool(_remote_url_tiers(cfg))


def _remote_url_tiers(cfg: Any) -> frozenset[str]:
    """The tiers a remote URL resolves for (env, then config.json). With none, a peer.yml is the large tier's."""
    from maxim.peer.config import read_peer_config
    from maxim.runtime.config_loader import resolve_setting

    tiers = {t for t in ("large", "medium", "small") if resolve_setting(f"lanes.{t}.remote_url", config=cfg)[0]}
    return frozenset(tiers or ({"large"} if read_peer_config() is not None else ()))


def _chosen_profile(cfg: Any) -> str | None:
    """``llm.profile`` as the next build resolves it. A ``MAXIM_LLM_PROFILE`` that a projection of an older config wrote
    is not the user's: the build undoes it first (:func:`_undo_lane_env_projection`), so config.json answers."""
    from maxim.runtime.config_loader import config_generation, resolve_setting

    with _lane_env_lock:
        written = _lane_env_written.get("MAXIM_LLM_PROFILE")
        outdated = _lane_env_generation != config_generation()
    if outdated and written is not None and os.environ.get("MAXIM_LLM_PROFILE") == written[1]:
        return (written[0] or "").strip() or cfg.llm.profile
    return resolve_setting("llm.profile", config=cfg)[0]


def large_lane_is_set_up() -> bool:
    """Whether the user set up what serves the large lane: a saved placement, or a leader. With one, a Python entry point
    called with no model hands its build none (#2087). Unlike :func:`_setup_outranks_local`, a URL on the medium or small
    lane alone does not count, since the build would then pick a large model of its own; and an exported large URL counts
    while ``MAXIM_DISABLE_PEER_CONFIG`` keeps the saved leader out, since the lane reads it from the environment.

    Reads only, and reads the process's config (``get_config``), where the build takes its placements from: a config
    another process saved is seen after a restart. A no lets the caller name a model, which any build then serves."""
    from maxim.runtime.config_loader import config_generation, get_config

    cfg = get_config()
    if cfg.lanes.large.placement:
        return True
    with _lane_env_lock:
        projected = _lane_env_applied and _lane_env_generation == config_generation()
    if projected:  # the next build keeps this projection, whatever peer.yml says by now: its URL is the answer
        return bool(_exported_large_url())
    if _peer_config_disabled():
        return bool(_exported_large_url())
    return "large" in _remote_url_tiers(cfg)


def saved_cloud_model_refusal() -> str | None:
    """Why the large lane's saved cloud model cannot answer, or None: the cloud switched off, no API key, or its SDK
    missing. Asked before a run, since the router builds either way and then fails every call. Not asked of a lane with
    another way to answer: a second placement, or a ``MAXIM_CLOUD_FALLBACK_MODEL`` or ``llm.profile`` that can run. A placement
    with its own URL needs no provider key (a gateway may take none)."""
    from maxim.models.language.config import (
        cloud_profile_refusal,
        cloud_switch,
        get_profile,
        normalize_llm_profile,
        profile_cloud_flag,
    )
    from maxim.runtime.config_loader import get_config, resolve_api_key_ref

    cfg = get_config()
    placed = cfg.lanes.large.placement
    if len(placed) != 1 or placed[0].origin != Origin.CLOUD.value or not placed[0].model:
        return None
    chosen = _chosen_profile(cfg)
    if chosen and profile_cloud_flag(chosen) is not True:
        return None
    saved = f"The cloud model you set up, {placed[0].model!r},"
    if cloud_switch() is False:
        return f"{saved} is switched off.\n  Fix: maxim config set cloud.enabled true, or pass model= a local one"
    names = [chosen, os.environ.get("MAXIM_CLOUD_FALLBACK_MODEL", "").strip()]
    others = [get_profile(normalize_llm_profile(name)) for name in names if name]
    if placed[0].url or any(other and cloud_profile_refusal(other) is None for other in others):
        return None
    profile = dict(get_profile(normalize_llm_profile(placed[0].model)) or {})
    if resolve_api_key_ref(placed[0].api_key_ref):
        profile["api_key_env"] = ""  # the placement brings its own key
    reason = cloud_profile_refusal(profile)
    return None if reason is None else f"{saved} {reason}"


def _require_valid_user_profiles() -> None:
    """``build_primary_router``'s first step: :func:`maxim.models.language.config.require_valid_user_profiles`.
    Its profile reads sit behind ``except Exception`` fallbacks (tier detection's ``profile_available`` would answer
    "no local file" and quietly pick a smaller model), so a malformed ``profiles.yml`` is refused before any of them."""
    from maxim.models.language.config import require_valid_user_profiles

    require_valid_user_profiles()


def _require_valid_llm_routing() -> None:
    """``build_primary_router``'s first step: :func:`maxim.runtime.lane_models.require_valid_llm_routing` (#1601)."""
    from maxim.runtime.lane_models import require_valid_llm_routing

    require_valid_llm_routing()


def _apply_llm_json_tiers(lane_configs: dict[str, Any], capabilities: Any, *, profile: str | None) -> tuple[dict, dict]:
    """The llm.json ``tiers`` overlay on the detected lanes, and the ``functions`` section, which
    ``require_valid_llm_routing`` has already refused unless it is empty (#1601).

    Every local lane's backend serves the session's model when one is set (``_build_local_backend`` resolves
    ``build_profile`` first: ``--llm``, ``MAXIM_LLM_PROFILE``, config.json ``llm.profile`` or the persisted choice). So a
    ``tiers`` ``model_profile`` that names another model would be reported, preflighted and pinned, but never served:
    it refuses instead (owner decision 2026-11-27)."""
    from maxim.exceptions import LLMRoutingConfigInvalid
    from maxim.runtime.lane_models import apply_tier_config_overrides, require_valid_llm_routing

    tiers, functions = require_valid_llm_routing()
    session = _build_profile(profile)
    # Where the session model came from, for the message: a build handed its profile (--llm, a dual-LLM run's
    # --aut-model, a benchmarked model) or the process's (review W/E: the AUT build named the wrong source).
    source = (
        "this build's requested model (--llm, --aut-model or a benchmarked model)"
        if profile
        else "MAXIM_LLM_PROFILE, config.json llm.profile or the persisted --llm choice"
    )
    for lane, entry in tiers.items():
        chosen = entry.get("model_profile")
        if session and chosen and chosen != session:
            raise LLMRoutingConfigInvalid(
                f"llm.json tiers.{lane}.model_profile is {chosen!r}, but this build serves {session!r} on every lane "
                f"it starts (from {source}), so the tier's model would never run. Remove the tiers model_profile, or "
                "use the same profile for the session",
                context={"lane": lane, "tiers_profile": chosen, "session_profile": session},
            )
    if tiers:
        lane_configs = apply_tier_config_overrides(lane_configs, tiers, vram_gb=getattr(capabilities, "vram_gb", None))
    return lane_configs, functions


def _router_build_preflight(logger: Any | None) -> None:
    """``build_primary_router``'s first step: engage the offline latch from ``llm.offline`` (#1315 item 10a; before
    the process services, capability detection, a URL probe or auto-spawn can spawn or dial, and for a library caller
    such as ``maxim.create.router()`` that never ran ``cli.main``), then :func:`_start_process_services` (#1610),
    :func:`_require_valid_user_profiles` and :func:`_require_valid_llm_routing` (#1601: before a model is downloaded or a
    server spawned)."""
    from maxim.runtime.config_loader import engage_offline_and_require_loadable_config

    engage_offline_and_require_loadable_config()  # a config.json that does not load refuses before any service (D1)
    _start_process_services(logger)
    _require_valid_user_profiles()
    _require_valid_llm_routing()


def _capabilities_or_detected(capabilities: Any | None) -> Any:
    """``capabilities``, or this machine's, detected (moved verbatim out of ``build_primary_router`` for rule T)."""
    from maxim.runtime.capabilities import RuntimeCapabilities, detect_compute_resources

    if capabilities is None:
        has_gpu, gpu_type, vram_gb, ram_gb = detect_compute_resources()
        capabilities = RuntimeCapabilities(
            has_gpu=has_gpu,
            gpu_type=gpu_type,
            vram_gb=vram_gb,
            ram_gb=ram_gb,
        )
    return capabilities


def _append_decision_record(
    capabilities: Any,
    lane_configs: dict[str, Any],
    _auto_spawn_sources: dict[str, str],
    _has_peer_config: bool,
    logger: Any | None,
    profile: str | None,
) -> None:
    """``build_primary_router``'s post-mortem record (moved for rule T, #1538), which names the build's ``profile``."""
    # P9: persist a post-mortem record of this routing decision so the
    # user can run `maxim doctor --last-decision` later and see exactly
    # which env vars + capabilities + probe outcomes produced this
    # configuration. Best-effort — never fails the build.
    try:
        from maxim.runtime import decision_log

        record = decision_log.build_record(
            caps=capabilities,
            final_lane_configs=lane_configs,
            decision_sources=_derive_decision_sources(lane_configs, _auto_spawn_sources),
            peer_config_loaded=_has_peer_config,
            build_profile=profile,
        )
        decision_log.append_record(record)
    except Exception as e:
        if logger is not None:
            logger.debug("decision_log append failed (non-fatal): %s", e)


def _add_remote_large_placeholder(lane_configs: dict[str, Any]) -> None:
    """``build_primary_router``'s remote large-tier placeholder (moved verbatim for rule T, #1538)."""
    # If peer config provides a remote URL for the large tier but local
    # hardware didn't create one (e.g., Mac with no CUDA GPU), inject a
    # large tier placeholder so apply_lane_env_overrides() can wire it
    # to the leader. The remote URL IS the large tier — the leader's GPU.
    if "large" not in lane_configs:
        _large_url = os.environ.get("MAXIM_LANE_LARGE_REMOTE_URL", "").strip()
        if _large_url:
            lane_configs["large"] = LaneConfig(
                name="large",
                max_workers=1,
                requires_gpu=False,  # Remote — no local GPU needed
            )


def _function_router_for(lane_configs: dict[str, Any], _llm_json_func_config: dict) -> Any:
    """``build_primary_router``'s FunctionRouter (moved verbatim for rule T, #1538)."""
    from maxim.runtime.lane_models import load_function_overrides

    # Build FunctionRouter with available tiers derived from lane_configs
    from maxim.runtime.function_router import DEFAULT_FUNCTIONS, FunctionRouter

    available_tiers = set(lane_configs.keys())
    functions = dict(DEFAULT_FUNCTIONS)
    if _llm_json_func_config:
        functions.update(load_function_overrides(_llm_json_func_config))
    fn_router = FunctionRouter(functions=functions, available_tiers=available_tiers)
    return fn_router


def _start_heartbeat_if_enabled() -> None:
    """``build_primary_router``'s heartbeat start (moved verbatim for rule T, #1538)."""
    # Start heartbeat monitor if enabled via env flags (peer or solo mode)
    try:
        from maxim.runtime.heartbeat import get_heartbeat_monitor, should_enable_heartbeat

        if should_enable_heartbeat():
            get_heartbeat_monitor().start()
    except Exception:
        pass


def _start_process_services(logger: Any | None) -> None:
    """``build_primary_router``'s process services, first thing in the build: the claimed leader's tunnel and
    heartbeat (``leader_mode.start_claimed_leader_services``, a no-op unless this process owns them, #1610), then the
    env-enabled heartbeat (:func:`_start_heartbeat_if_enabled`)."""
    from maxim.runtime.leader_mode import start_claimed_leader_services

    start_claimed_leader_services(logger)
    _start_heartbeat_if_enabled()


def build_primary_router(
    capabilities: Any | None = None,
    *,
    logger: Any | None = None,
    profile: str | None = None,
    interactive: Literal[False] | None = None,
) -> tuple[Any | None, "LaneBackendManager"]:
    """Build the infer-lane LLMRouter + its owning LaneBackendManager.

    Single source of truth for primary LLM construction. Both the agentic
    runtime and the simulation orchestrator call this so they share exactly
    the same lane/remote/gating logic — no more duplicate model loads.

    Pipeline:
      1. Detect RuntimeCapabilities if not provided.
      2. Clone DEFAULT_LANES + apply capability-driven profile assignments
         (Phase 2).
      3. Apply MAXIM_LANE_{NAME}_REMOTE_URL / _MODEL / _API_KEY env overrides
         (Phase 4).
      4. Construct LaneBackendManager with the gates (Phase 3 + 4 safety).
      5. Return (manager.get_backend("large"), manager).

    ``profile`` is the model this build serves, for a caller with its own (the dual-LLM AUT, ``maxim.create``). It
    wins over ``MAXIM_LLM_PROFILE`` everywhere that variable steers the build, and the manager keeps it for the lanes
    it builds later. Pass it here, never by writing the env var around the call (#1538).
    ``interactive=False``: the preflight never asks to download (#1658); the default asks on the main thread only.

    Returns (None, manager) if the large tier resolves to nothing — e.g. the
    tier has no profile AND no remote URL, the backend build fails, or the
    LLMConfig ends up disabled. Callers should fall back to their own default
    LLMRouter construction in that case.

    Raises:
        BackendGateError: if the safety gates (MAXIM_MAX_CONCURRENT_BACKENDS
        or MAXIM_MAX_CLOUD_LANES) refuse the request. Surface this to the
        user; it means their configuration exceeds the declared limits.
    """
    from maxim.runtime.lane_models import (
        apply_lane_env_overrides,
        detect_tiers,
    )

    _refuse_unserved_cloud_lane_env()  # before anything spawns, pins or projects env (#1781)
    _router_build_preflight(logger)  # offline engage, then the leader owner's tunnel + heartbeat (#1610), profiles
    profile = _normalized_build_profile(profile)

    # Lane-routing auto-load (C4 of config_unification.md):
    #
    # 1. The IM5 fold auto-migration shim in config_loader.load_config()
    #    has already moved peer.yml → config.json on first startup when
    #    conditions matched (config.json absent + peer.yml present +
    #    cloudflared absent), so subsequent startups read from
    #    config.json::lanes.large.* via the unified resolve_setting
    #    precedence chain.
    # 2. For ongoing back-compat with downstream code that reads the
    #    MAXIM_LANE_LARGE_REMOTE_* env vars directly, populate them
    #    from resolve_setting here when they aren't already set. This
    #    is the compat shim that lets the rest of the runtime not
    #    care whether the value came from env, config.json, or peer.yml.
    # 3. Self-hosted classification preservation (IM5 audit note):
    #    when lanes.large.remote_url resolves from env or config (not
    #    from cloud config), set MAXIM_MAX_CLOUD_LANES=1 so the cloud-
    #    lane gate doesn't refuse the request. Cloud-provider opt-in
    #    stays explicit via config.json::cloud.enabled.
    # 4. peer.yml fallback (deprecated, compat-read): if neither
    #    config.json nor env has the data but peer.yml still does
    #    (e.g., cloudflared-present case where auto-migration didn't
    #    fire), populate from peer.yml with a once-per-startup INFO
    #    deprecation log.
    #
    # This MUST run before the persisted model restore below — the
    # lane config signals "my large tier lives on the leader", and
    # restoring a stale local profile would cause
    # _apply_local_llm_override to clear the remote_url and silently
    # route everything locally.
    _has_peer_config, _derived_at = _project_lane_env_for_build(logger, restore_persisted=not profile)

    # The pre-upgrade pin (peer_leader_flexibility_plan F0.3) is dormant since 2026-12-30: it only records itself
    # as spent (see its docstring for why it no longer pins).
    _maybe_pin_pre_upgrade_profile()

    # Note: the old "reconcile --language-model with peer remote config"
    # block used to live here. It rewrote `--llm <local>` into
    # "send <local> as model name to leader" on peer configs, which
    # was the wrong default — the leader ignores the requested model
    # name and serves whatever is loaded. The correct precedence is
    # now applied after tier detection via _apply_local_llm_override,
    # which clears remote_url on the affected lane so the user's
    # local profile actually runs locally. See peer_leader_flexibility
    # plan P1 for the rationale and precedence table.

    capabilities = _capabilities_or_detected(capabilities)

    try:
        lane_configs = detect_tiers(
            capabilities,
            profile_available=_profile_has_local_file,
            profile=profile,
        )
    except Exception as e:
        if logger is not None:
            logger.warning("Tier detection failed (using defaults): %s", e)
        from maxim.runtime.worker_pool import DEFAULT_TIERS

        lane_configs = {name: dataclasses.replace(cfg) for name, cfg in DEFAULT_TIERS.items()}

    _add_remote_large_placeholder(lane_configs)

    lane_configs, _llm_json_func_config = _apply_llm_json_tiers(lane_configs, capabilities, profile=profile)

    lane_configs = apply_lane_env_overrides(lane_configs)
    # lane_capability_placement_split.md Phase 3c: apply the declarative
    # config.json placement as the BASE (config → LaneConfig.placement). CLI
    # flags (--cloud-lane / --cloud-fallback / --llm) edit placement on top of
    # this base below, preserving the CLI > config precedence chain.
    lane_configs = _apply_config_placements(lane_configs, logger, derived_at=_derived_at)
    lane_configs = _apply_cloud_cli_overrides(lane_configs, logger)
    # Local --llm <profile> override: runs AFTER cloud overrides so that
    # when both --llm and --cloud-lane are set, cloud wins for the
    # lane it targets while local wins for anything else. See P1 in
    # docs/plans/archive/peer_leader_flexibility_plan.md for the full precedence
    # table and the rationale for clearing remote_url here.
    lane_configs = _apply_local_llm_override(lane_configs, logger, profile=profile)

    # P5: ensure each local-lane profile has an on-disk GGUF. If the user
    # is offline + non-tty + has not opted in to auto-download, this is a
    # no-op (the lane keeps its missing profile, llm_server load fails,
    # and the existing fallback paths take over). When the file is
    # missing AND the user is interactive (or set --auto-download), this
    # downloads the GGUF before auto-spawn tries to load it. On failure,
    # we re-walk the tier table with the missing profile filtered out so
    # the lane lands on the next-smaller model the user already has.
    _declined: set[str] = set()
    _large_declined: set[str] = set()  # of those, the large lane's: the router's own model (#1658 review round)
    lane_configs = _ensure_lane_profiles_available(
        lane_configs,
        capabilities,
        logger,
        profile=profile,
        declined_out=_declined,
        interactive=interactive,
        large_declined_out=_large_declined,
    )

    # Health-check any user-supplied remote_url before wiring a lane to it.
    # Catches stale env vars pointing at servers that have since shut down —
    # drops the remote_url so auto-spawn can take over instead of failing
    # every request with a connection error.
    lane_configs = _validate_remote_urls(lane_configs, logger)
    if _give_dropped_leader_lane_the_cpu_default(lane_configs, profile):
        lane_configs = _ensure_lane_profiles_available(  # the lane was remote when the preflight above ran
            lane_configs,
            capabilities,
            logger,
            declined_out=_declined,
            interactive=interactive,
            large_declined_out=_large_declined,
        )

    # Auto-spawn a local llama-cpp-server if:
    #  - GPU is available
    #  - infer lane has a local profile (not already remote)
    #  - MAXIM_AUTO_SPAWN_LLM_SERVER != 0
    # When it fires, the infer lane is rewritten to point at the spawned server.
    # ``_auto_spawn_sources`` captures whether each tier reused an existing
    # server (singleton check) or spawned a fresh one — fed into the decision
    # log so the Exp 37 harness preflight can distinguish a safe leader-local
    # reuse from the harness-on-leader cascade.
    _auto_spawn_sources: dict[str, str] = {}
    lane_configs = _maybe_auto_spawn_server(
        capabilities, lane_configs, logger, sources_out=_auto_spawn_sources, profile=profile
    )

    return _primary_router_and_manager(
        capabilities,
        lane_configs,
        logger,
        profile=profile,
        _has_peer_config=_has_peer_config,
        _auto_spawn_sources=_auto_spawn_sources,
        _llm_json_func_config=_llm_json_func_config,
        declined=_declined,
        large_declined=_large_declined,
    )


_REFUSE_WITHOUT_A_MODEL: ContextVar[bool] = ContextVar("maxim_refuse_without_a_model", default=False)


@contextmanager
def refuse_without_a_model() -> Iterator[None]:
    """In this scope a run whose build finds no usable model refuses, whether or not the caller named one (#2087). The
    Python API enters it: a call with no ``model`` serves the saved setup, and when that is gone (a leader that is down,
    no local model) the run must not go on with no LLM. The CLI's unnamed runs keep their no-LLM path."""
    token = _REFUSE_WITHOUT_A_MODEL.set(True)
    try:
        yield
    finally:
        _REFUSE_WITHOUT_A_MODEL.reset(token)


def build_run_router(
    capabilities: Any | None = None,
    *,
    logger: Any | None = None,
    profile: str | None = None,
    interactive: Literal[False] | None = None,
) -> tuple[Any | None, "LaneBackendManager | None"]:
    """A run's router: :func:`build_primary_router`, else the ``load_llm_config`` fallback, with its model usable.

    The one composition the run sites share (the sim's shared and AUT routers, research, the robot runtime, the
    console's talk), so none
    hand-builds the fallback (#1396 bullet 2). Whichever router it holds passes the consent check before it is returned
    and before anything warms it: the fallback is built by ``models/download.py::consented_router`` (the one consented
    builder); a primary router is checked (``router_model_problem``) only when its large lane runs in-process (a
    spawned server, a peer or a cloud lane has no local file here). A router whose providers include a cloud or peer
    tail (``--cloud-fallback``) keeps serving from it while its local file is missing. This check and the preflight
    inside :func:`build_primary_router` get one answer, resolved here once by
    :func:`maxim.models.download.consent_interactive`: ask only on the main thread, never with ``interactive=False``
    (#1658). Neither asks again for a profile the preflight already left missing
    (``LaneBackendManager.declined_profiles``). A model it refuses is recorded with its cause on
    ``LaneBackendManager.unusable_models``, beside the large lane's preflight declines.

    When the check fails: with ``profile`` (the caller named the model) the run refuses, typed
    (``LocalModelUnavailable``, carrying the check's cause; owner decision OD2), and ``build_primary_router``'s
    preflight already refuses a named registry model it could not download. Without ``profile``, ``(None, manager)``:
    the caller's own no-LLM path. An implicit build whose profile comes from ``MAXIM_LLM_PROFILE`` and is declined
    lands here too, with no LLM: the manager serves that env profile, not the preflight's re-walk (a filed residual).
    Inside :func:`refuse_without_a_model` (the Python API's runs) a build with no ``profile`` refuses the same way.
    """
    from maxim.models.download import LLM_DISABLED, consent_interactive, consented_router, router_model_problem
    from maxim.models.language.router import load_llm_config
    from maxim.models.language.types import LocalModelUnavailable

    interactive = consent_interactive(interactive)  # once, on this thread, for both checks (#1658)
    named = _normalized_build_profile(profile)  # build_primary_router and load_llm_config each resolve it themselves
    router, manager = build_primary_router(
        capabilities=capabilities, logger=logger, profile=profile, interactive=interactive
    )
    declined = manager.declined_profiles if manager is not None else frozenset()
    if router is None:
        llm_config = load_llm_config(profile_override=profile)
        router, cause = consented_router(llm_config, interactive=interactive, declined=declined, logger=logger)
        if cause == LLM_DISABLED:  # llm.json switches the LLM off: the caller's own no-LLM path, nothing refused
            return None, manager
        checked = _config_profile(llm_config)
    elif manager is not None and manager.get_lane_kind("large") == "local":
        checked = _config_profile(getattr(router, "cfg", None))
        cause = router_model_problem(router, interactive=interactive, declined=declined, logger=logger)
        router = router if cause is None else None
    else:
        return router, manager
    if router is not None:
        return router, manager
    if manager is not None and checked:  # the refused model, for a caller that names it (talk; #1658 review round)
        manager.unusable_models.setdefault(checked, cause or LocalModelUnavailable.NOT_DOWNLOADED)
    if named is not None or _REFUSE_WITHOUT_A_MODEL.get():
        raise LocalModelUnavailable(named or checked or "none", cause=cause or LocalModelUnavailable.NOT_DOWNLOADED)
    return None, manager


def _config_profile(cfg: Any) -> str:
    """The profile a router config loads (its ``profile``, else its ``model_base``), or ``""``."""
    return str(getattr(cfg, "profile", "") or getattr(cfg, "model_base", "") or "").strip()


def fallback_router_profile(profile_override: str | None = None) -> str | None:
    """The model the run sites' fallback router loads when the primary lane has no model (a GPU-less box, #1781).

    The ONE answer to that question, read the way :func:`build_run_router` builds the fallback: ``load_llm_config``
    (with the build's ``profile_override``), its profile through :func:`_config_profile`, and ``None`` when that config
    is disabled (``consented_router`` then builds nothing) or names no model. Reads config only: nothing is downloaded
    or loaded. An unreadable config RAISES, so each caller picks its own failure: doctor and the banner say
    "unresolved", the billing check fails closed. Callers: ``doctor/checks.py`` (tier rows), :func:`_fallback_banner_line`,
    :meth:`LaneBackendManager.has_cloud_billing_surface`."""
    from maxim.models.language.config import load_llm_config

    cfg = load_llm_config(profile_override=profile_override)
    if not getattr(cfg, "enabled", True):
        return None
    return _config_profile(cfg) or None


def _normalized_build_profile(profile: str | None) -> str | None:
    """The profile a build was handed, normalized once before anything reads it, or None.

    A blank profile is no profile, wherever it is read (#1538). An alias (``mistral-7b``, the API's default) becomes its
    registry key, so the preflight's registry check and its explicit-model refusal see the model the router will load
    (#1396 bullet 2: the raw alias skipped the preflight, and the router was built on the missing file)."""
    from maxim.models.language.config import normalize_llm_profile

    return normalize_llm_profile(profile) or None


def _primary_router_and_manager(
    capabilities: Any,
    lane_configs: dict[str, Any],
    logger: Any | None,
    *,
    profile: str | None,
    _has_peer_config: bool,
    _auto_spawn_sources: dict[str, str],
    _llm_json_func_config: dict,
    declined: set[str],
    large_declined: set[str],
) -> tuple[Any | None, "LaneBackendManager"]:
    """``build_primary_router``'s last step: the ``--cloud-fallback`` tail, the manager on the final lanes, its banner
    and decision record, and the large tier's router. ``declined`` (the profiles the preflight left missing) rides on the manager, so a later
    consent check in the same build does not ask again (``build_run_router``). Moved out of ``build_primary_router``
    (rule T)."""
    # --cloud-fallback: append a CLOUD fallback AFTER the primary is finalized.
    # Runs post-auto-spawn (review fold) so it materializes the FINAL primary —
    # incl. the auto-spawned-server remote_url — into the placement, rather than
    # freezing a pre-spawn in-process primary and silently bypassing the spawned
    # llama-cpp-server. For a derived lane this yields [<spawned/derived primary>,
    # CLOUD]; the tail-injection then builds the fallback once.
    lane_configs = _apply_cloud_fallback_override(lane_configs, logger, _has_peer_config)
    _warn_cloud_over_leader(logger, profile=profile, capabilities=capabilities)

    fn_router = _function_router_for(lane_configs, _llm_json_func_config)

    manager = LaneBackendManager(
        lane_configs,
        peer_owned=_has_peer_config,
        function_router=fn_router,
        profile_override=profile,
    )
    manager.declined_profiles = frozenset(declined)
    from maxim.models.language.types import LocalModelUnavailable

    manager.unusable_models = dict.fromkeys(sorted(large_declined), LocalModelUnavailable.NOT_DOWNLOADED)

    # The decision record first: it reads only lane_configs, and a build that raises below (BackendGateError, an
    # OfflineRefusal) must still leave this run's record for `maxim doctor --last-decision` (#1781 review).
    _append_decision_record(capabilities, lane_configs, _auto_spawn_sources, _has_peer_config, logger, profile)

    # Primary inference backend: the primary tier, the one lane a consumer resolves (#1781). Built before the banner, so
    # the banner and its billing line know whether model calls go to the fallback router (serves_through_fallback).
    router = manager.get_backend(PRIMARY_LANE_TIER)
    _say_text_goes_to_the_cloud(lane_configs, router, logger, profile)
    if router is not None and hasattr(router, "update_provider_n_ctx"):
        register_router(router)

    if logger is not None:
        logger.info("Lane assignments: %s", manager.describe())

    _print_lane_banner(manager)
    return router, manager


_PROBE_FIX_HINTS: dict[str, str] = {
    "ok": "",
    # Key-drift detection (post-config-unification UX fold, 2026-06-03):
    # canonical 401 cause is "your stored key differs from leader's
    # current key". Direct the operator at the rotate-and-re-paste
    # path. See peer/probe_classify.py for the long-form message.
    "auth_rejected": (
        "Stored API key likely doesn't match the leader's current key. "
        "On the leader: `maxim tunnel key show` (or `maxim tunnel key rotate` for "
        "a fresh key), then on this node: `maxim peer connect <leader-url>` and "
        "paste the fresh key"
    ),
    "dns_fail": "Check the hostname spelling in peer.yml or $MAXIM_LANE_*_REMOTE_URL",
    "tls_error": "Check the TLS certificate validity on the leader",
    "connection_refused": "Leader is not accepting connections — is `maxim` running there?",
    "timeout": "Leader did not respond in time — is it cold-loading a model?",
    "http_5xx": "Leader returned a server error — check `maxim peer logs`",
    "other": "Unexpected error — check `maxim peer logs`",
    "inference_broken": "Leader is up but its chat endpoint failed — check `maxim peer logs`",
    # #1609: ``busy`` keeps the lane (no failure is logged); ``loading`` drops it until the model is up.
    "busy": "Leader is generating for other requests; readiness was not probed",
    "loading": "Leader proxy is up but its LLM server is not ready — wait, then check `maxim peer llm --status`",
}


def _log_probe_failure(
    log: Any | None,
    lane_name: str,
    url: str,
    result: Any,  # ProbeResult
) -> None:
    """Emit a structured warning with an outcome-specific fix hint."""
    if log is None:
        return
    hint = _PROBE_FIX_HINTS.get(result.outcome, "unknown outcome")
    log.warning(
        "Lane '%s' probe failed (outcome=%s, url=%s): %s. Fix: %s. Falling back to local model selection.",
        lane_name,
        result.outcome,
        url,
        result.detail,
        hint,
    )


def _probe_freshness_s(outcome: str, ttl_s: float) -> float:
    """How long a cached probe outcome is trusted (#1609): the operator's ``ttl_s`` for ``ok`` and ``auth_rejected``,
    else ``min(ttl_s, probe_cache.ttl_for_outcome(outcome))``."""
    from maxim.runtime import probe_cache

    if outcome in ("ok", "auth_rejected"):
        return ttl_s
    return min(ttl_s, probe_cache.ttl_for_outcome(outcome))


def _give_dropped_leader_lane_the_cpu_default(lane_configs: dict[str, Any], profile: str | None) -> bool:
    """On a GPU-less box, name the default model on the large lane whose unreachable leader was just dropped: with no
    model it is no primary, and a ``--cloud-fallback`` tail has nothing to follow. In place; True when it did."""
    cfg = lane_configs.get("large")
    if cfg is None or cfg.placement or cfg.remote_url or cfg.model_profile or not _serves_cpu_default(profile):
        return False
    lane_configs["large"] = dataclasses.replace(cfg, model_profile=CPU_DEFAULT_PROFILE)
    return True


def _validate_remote_urls(lane_configs: dict[str, Any], logger: Any | None) -> dict[str, Any]:
    """Probe each lane's remote_url and drop unreachable ones.

    Replaces the older "skip public URLs" heuristic with a structured
    probe via :meth:`_MaximPeerBackend.for_url(...).health_check` backed by a
    short-TTL on-disk cache (:mod:`maxim.runtime.probe_cache`). Catches
    dead Cloudflare tunnels that the previous "loopback only" guard
    would have left wired to the lane, generating retry storms on every
    real request.

    Behavior:
      * Empty remote_url, or a lane no consumer resolves (``SERVED_LANE_TIERS``, #1781) → skip.
      * ``MAXIM_SKIP_REMOTE_PROBE=1`` → skip entirely (CI escape hatch).
      * Cache hit fresher than ``MAXIM_REMOTE_PROBE_CACHE_TTL_S`` (default
        60 s; ``_probe_freshness_s``: a failure or transient outcome is
        capped by its own shorter window, #1609) → use cached outcome.
      * Otherwise probe with two-attempt retry, persist the result.
      * ``ok`` / ``auth_rejected`` / ``busy`` → keep the lane wired. ``auth_rejected``
        emits a warning so the user knows to rotate the key, but the
        leader is still alive so we don't fall back locally. ``busy``
        (#1609): the leader proxy reported requests in flight, so no
        readiness completion was sent; ``loading`` is dropped like a failure.
      * Anything else → log a structured warning + drop ``remote_url`` so
        auto-spawn or local fallback takes over.

    Offline (#1315 item 10a) nothing is probed and nothing is dropped or cached: a remote lane stays wired, so the
    router build refuses it by name instead of a silent local fallback.
    """
    if _offline.is_offline():
        return dict(lane_configs)
    if os.environ.get("MAXIM_SKIP_REMOTE_PROBE", "").strip().lower() in (
        "1",
        "true",
        "t",
        "yes",
        "y",
        "on",
    ):
        return dict(lane_configs)

    from maxim.models.language.maxim_peer_backend import _MaximPeerBackend
    from maxim.runtime import probe_cache
    from maxim.runtime.llm_server import ProbeResult

    ttl_s = _safe_float_env("MAXIM_REMOTE_PROBE_CACHE_TTL_S", 60.0, min_value=0.0, max_value=600.0)
    # First-attempt timeout: 1.5s handles a warm-but-cold httpx connection
    # (measured ~710ms on Mac→Cloudflare→RTX5080). Previous default of 0.8s
    # was within 90ms of the measured cold-connection latency — any
    # system/DNS hiccup caused a false negative.
    first_timeout = _safe_float_env("MAXIM_REMOTE_PROBE_FIRST_TIMEOUT_S", 1.5, min_value=0.2, max_value=5.0)
    # Retry timeout: 8.0s handles a dormant Cloudflare tunnel that needs to
    # re-establish its origin connection (observed >2.5s after 8+ minutes of
    # inactivity). Previous default of 2.5s fell in the gap between
    # "warm tunnel fast" and "dormant tunnel re-establishing".
    retry_timeout = _safe_float_env("MAXIM_REMOTE_PROBE_RETRY_TIMEOUT_S", 8.0, min_value=0.5, max_value=10.0)

    cache = probe_cache.load_cache()
    cache_dirty = False
    out = dict(lane_configs)

    for name, cfg in lane_configs.items():
        url = getattr(cfg, "remote_url", None)
        if not url or name not in SERVED_LANE_TIERS:  # an unserved lane's URL is never dialled (#1781)
            continue

        cached = cache.get(url)
        # #1609: the per-outcome table only SHORTENS the operator's window, and never for the lane-keeping steady
        # outcomes: ``ok`` and ``auth_rejected`` keep MAXIM_REMOTE_PROBE_CACHE_TTL_S (0-600 s); every other outcome
        # is re-probed after min(ttl_s, its own window), 15 s for inference_broken, busy and loading.
        fresh_s = _probe_freshness_s(str(cached.get("outcome", "other")), ttl_s) if cached else 0.0
        if cached and probe_cache.is_fresh(cached, fresh_s):
            result = ProbeResult(
                url=url,
                outcome=cached.get("outcome", "other"),
                detail=cached.get("detail", ""),
                latency_ms=cached.get("latency_ms"),
            )
        else:
            result = _MaximPeerBackend.for_url(
                url,
                api_key=cfg.remote_api_key,
            ).health_check(
                first_timeout_s=first_timeout,
                retry_timeout_s=retry_timeout,
            )
            cache[url] = {
                "outcome": result.outcome,
                "detail": result.detail,
                "probed_at": time.time(),
                "latency_ms": result.latency_ms,
            }
            cache_dirty = True

        if result.outcome == "auth_rejected":
            # Leader is alive but rejected the key. KEEP the lane wired —
            # the user needs to rotate the key, not fall back to local.
            if logger is not None:
                logger.warning(
                    "Lane '%s' auth_rejected by %s. Fix: %s",
                    name,
                    url,
                    _PROBE_FIX_HINTS["auth_rejected"],
                )
            continue
        if result.outcome == "ok":
            continue
        if result.outcome == "busy":
            # #1609 (owner decision 3): the leader answered and its proxy reported requests in flight, so stage 2 was
            # not sent. A busy leader keeps its lane; only a timeout with nothing in flight drops it.
            if logger is not None:
                logger.info("Lane '%s': leader at %s is busy (%s); keeping the lane", name, url, result.detail)
            continue

        _log_probe_failure(logger, name, url, result)
        out[name] = dataclasses.replace(cfg, remote_url=None, remote_model=None, remote_api_key=None)

    if cache_dirty:
        probe_cache.save_cache(cache)
    return out


# Decision-source value marking a lane that reused an already-running
# llama-cpp-server (the singleton-check path). Distinct from "tier_table"
# (the cascade signature: a sub-sim spawned its OWN local server) so the
# Exp 37 harness preflight can tell a safe leader-local reuse apart from
# the failure class. See decision_log.py / benchmark_cross_session.py.
_REUSED_SERVER_SOURCE = "reused_server"


def _derive_decision_sources(
    lane_configs: dict[str, Any],
    auto_spawn_sources: dict[str, str],
) -> dict[str, str]:
    """Attribute a routing ``source`` to each lane for the decision log.

    Precedence per tier:
      1. An explicit source recorded by ``_maybe_auto_spawn_server``
         (``"reused_server"`` for the singleton-reuse path, ``"tier_table"``
         for a fresh local spawn).
      2. ``"env"`` when ``MAXIM_LANE_<TIER>_REMOTE_URL`` is set non-empty
         (also covers config.json values, which ``_apply_lane_config_to_env``
         setdefaults into the same env var).
      3. ``"config"`` when the lane carries a ``remote_url`` from another
         resolution path.
      4. ``"tier_table"`` otherwise (in-process local inference — the
         sub-sim is doing its own large-tier work).

    The Exp 37 harness preflight rejects ``"tier_table"`` on the large tier
    as the harness-on-leader cascade signature; ``"reused_server"`` and
    ``"env"`` are the safe states.
    """
    sources: dict[str, str] = {}
    for tier, cfg in lane_configs.items():
        if tier in auto_spawn_sources:
            sources[tier] = auto_spawn_sources[tier]
            continue
        env_key = f"MAXIM_LANE_{tier.upper()}_REMOTE_URL"
        if os.environ.get(env_key, "").strip():
            sources[tier] = "env"
        elif getattr(cfg, "remote_url", None):
            sources[tier] = "config"
        else:
            sources[tier] = "tier_table"
    return sources


def _server_key_fields(infer_cfg: Any, api_key: str, logger: Any | None) -> dict[str, Any]:
    """The lane fields that point a lane's client at a server THIS process spawned or reused: its key, assigned
    outright (#1314). An operator's lane key for this tier (set with no URL, so it described no server) cannot
    authenticate to our server, which holds ``api_key``; it is ignored with one WARNING rather than sent to 401 every
    call. ``remote_api_key_is_server_key`` tells ``_build_remote_backend`` to carry the key on the lane's provider
    entry rather than the process env, so a stale value earlier in the process (or a peer-setup export) cannot win
    either, and child processes never inherit the key."""
    if infer_cfg.remote_api_key and infer_cfg.remote_api_key != api_key:
        (logger if logger is not None else logging.getLogger(__name__)).warning(
            "Lane '%s': ignoring the configured lane API key for the local llama-cpp-server this process "
            "started or reused; that server holds the role's key (#1314).",
            infer_cfg.name,
        )
    return {"remote_api_key": api_key, "remote_api_key_is_server_key": True}


def _route_to_reused_server(
    lane_configs: dict[str, Any],
    _infer_tier: str,
    infer_cfg: Any,
    existing_url: str,
    port: int,
    api_key: str,
    effective_profile: str,
    sources_out: dict[str, str] | None,
    logger: Any | None,
) -> dict[str, Any]:
    """``_maybe_auto_spawn_server``'s reuse branch: point the tier at the server already serving the right model on
    ``existing_url``, after checking it from outside, and stamp what is known about it."""
    from maxim.runtime.local_server_spawner import verify_llm_server_exposure

    # Checked from outside before we route to it (see verify_llm_server_exposure).
    verify_llm_server_exposure(port, allow_authenticated_lan=True)
    if _server_mod._active_spawner is not None and _server_mod._active_spawner.is_running:
        # We spawned this server in this process — refresh tracking.
        _server_mod._active_model = effective_profile
        _server_mod._llm_start_time = time.time()
    if sources_out is not None:
        sources_out[_infer_tier] = _REUSED_SERVER_SOURCE
    # n_ctx leg 3: when the reused server is one WE spawned in this
    # process, we know exactly what context it serves — stamp it so the
    # budgeter's belief matches. An externally-started server's n_ctx is
    # unknowable here; leave served_n_ctx unset rather than guess.
    _reused_served_n_ctx: int | None = None
    if (
        _server_mod._active_spawner is not None
        and _server_mod._active_spawner.is_running
        # Port identity: the reuse probe hit existing_url (current
        # MAXIM_AUTO_SPAWN_PORT). Our spawner's n_ctx describes OUR
        # server — if the env changed mid-process, a different
        # matching-model server may be answering on the new port.
        and _server_mod._active_spawner.base_url == existing_url
    ):
        _reused_served_n_ctx = int(_server_mod._active_spawner.n_ctx or 0) or None
    out = dict(lane_configs)
    out[_infer_tier] = dataclasses.replace(
        infer_cfg,
        remote_url=existing_url,
        remote_model=effective_profile,
        **_server_key_fields(infer_cfg, api_key, logger),
        served_n_ctx=_reused_served_n_ctx or infer_cfg.served_n_ctx,
    )
    return out


def _lane_profile_is_cloud(infer_cfg: Any, infer_tier: str, logger: Any) -> bool:
    """True when the lane's own profile is a cloud profile, so ``_maybe_auto_spawn_server`` skips (logged). Moved
    out of that function for rule T (#1315 step 0a: its profile read now goes through ``get_profile``)."""
    try:
        from maxim.models.language.config import get_profile

        _lane_profile_data = get_profile(infer_cfg.model_profile) or {}
        if _lane_profile_data.get("cloud"):
            if logger is not None:
                logger.info(
                    "Auto-spawn skipped: lane '%s' is configured for cloud profile '%s' (no local GGUF needed)",
                    infer_tier,
                    infer_cfg.model_profile,
                )
            return True
    except Exception as e:
        if logger is not None:  # the caller's logger is optional (the info branch above checks it too)
            logger.debug("Cloud-profile detection failed, continuing auto-spawn check: %s", e)
    return False


def _auto_spawn_ruled_out(capabilities: Any) -> bool:
    """The auto-spawn guards that need no lane: offline (before the :8100 probe, the lsof fallback and any spawn;
    #1315 item 10, V8), an explicit ``MAXIM_AUTO_SPAWN_LLM_SERVER`` opt-out, or no GPU."""
    if _offline.is_offline():
        return True
    auto_raw = os.environ.get("MAXIM_AUTO_SPAWN_LLM_SERVER", "").strip().lower()
    if auto_raw in ("0", "false", "f", "no", "n", "off"):
        return True
    return capabilities is None or not getattr(capabilities, "has_gpu", False)


def _auto_spawn_timeout_s() -> float:
    """``MAXIM_AUTO_SPAWN_TIMEOUT_S`` (default 120): how long a spawn may load, and how long a busy server on the port
    is waited for (#1344 PR 3a)."""
    try:
        return float(os.environ.get("MAXIM_AUTO_SPAWN_TIMEOUT_S", "120.0"))
    except ValueError:
        return 120.0


def _existing_server_decision(
    existing_url: str, port: int, api_key: str, model_path: str, effective_profile: str, logger: Any | None
) -> str:
    """``_maybe_auto_spawn_server``'s singleton check: "reuse" a server already serving this model on the port, or
    "spawn" on a free port. A server that did not answer in time is never killed (#1344 PR 3a): our own is reused, a
    busy keyed one is waited for, anything else refuses (``llm_server.preflight_spawn``).

    The reuse is the structural fix for the harness-on-leader cascade (CLAUDE.md "Don't run the benchmark harness on
    the same machine as the leader"): a sub-sim that auto-detects leader role on the leader machine must NOT kill the
    leader's live server (port collision → dead upstream → 502s → operator kills maxim → cloudflared dies → tunnel
    down → 530s). Probes via the canonical entry point and fails loud on a wrong-model server."""
    from maxim.runtime.llm_server import check_existing_llm_server, preflight_spawn

    decision = check_existing_llm_server(
        url=existing_url,
        api_key=api_key,
        expected_model_path=model_path,
        expected_profile=effective_profile,
        logger=logger,
    )
    if decision == "spawn":  # nothing answered in time: free, busy, or not ours
        decision = preflight_spawn(
            url=existing_url,
            port=port,
            api_key=api_key,
            expected_model_path=model_path,
            expected_profile=effective_profile,
            budget_s=_auto_spawn_timeout_s(),
            logger=logger,
        )
    return decision


def _auto_spawn_profile(infer_cfg: Any, profile: str | None, logger: Any | None) -> str:
    """The profile auto-spawn serves: the build's profile (:func:`_build_profile`), else a persisted model from a
    previous `maxim peer llm` swap, else the lane's own."""
    # Check for a persisted model from a previous `maxim peer llm` swap.
    # This survives os.execv restarts so the leader comes back with the
    # same model the user selected, not the default profile.
    # Explicit --language-model / MAXIM_LLM_PROFILE takes priority over
    # persisted model — the user's CLI flag is the strongest signal.
    cli_profile = _build_profile(profile)
    persisted = _read_persisted_model()
    if cli_profile:
        effective_profile = cli_profile
    else:
        effective_profile = persisted or infer_cfg.model_profile
    if persisted and not cli_profile and logger is not None:
        logger.info("Auto-spawn: using persisted model '%s' from previous swap", persisted)
    return effective_profile


def _auto_spawn_model(effective_profile: str, infer_cfg: Any, logger: Any | None) -> tuple[str, str] | None:
    """The profile's GGUF path and prompt style, or None (warned) when there is no file to serve."""
    # Resolve the profile's GGUF path
    try:
        from maxim.models.language.config import load_llm_config

        profile_cfg = load_llm_config(profile_override=effective_profile)
        model_path = getattr(profile_cfg, "model_path", "")
    except Exception as e:
        if logger is not None:
            logger.warning("Auto-spawn: failed to resolve model profile %r: %s", effective_profile, e)
        return None
    if not model_path or not Path(model_path).is_file():
        if logger is not None:
            logger.warning(
                "Auto-spawn skipped: GGUF file not found at %s (profile=%s). "
                "Run: maxim --list-models to see download status, or set MAXIM_LLM_PROFILE.",
                model_path,
                infer_cfg.model_profile,
            )
        return None
    return model_path, profile_cfg.prompt_style


def _auto_spawn_chat_format(
    model_path: str, prompt_style: str, lane_profile: str, role: str, logger: Any | None
) -> Any | None:
    """The server's chat format (#2071), or None (reported) when none fits: the lane then runs its own profile in
    process, where the prompt is built from that profile's style. Never a guess at ChatML."""
    from maxim.exceptions import ServerChatFormatError
    from maxim.runtime.server_chat_format import resolve_server_chat_format

    try:
        return resolve_server_chat_format(model_path, prompt_style)
    except ServerChatFormatError as e:
        if logger is not None:
            logger.warning("Auto-spawn skipped, falling back to in-process inference with %s: %s", lane_profile, e)
            if role == "leader":
                logger.error("This leader has no model server, so peers get no model. Restart it with another model.")
        return None


def _warn_reused_chat_format(model_path: str, prompt_style: str, port: int, logger: Any | None) -> None:
    """Warn when a server this process did not start may be sending the model the wrong format (#2071)."""
    ours = _server_mod._active_spawner
    if logger is None or (ours is not None and ours.is_running and ours.base_url == f"http://127.0.0.1:{port}/v1"):
        return
    from maxim.runtime.server_chat_format import reused_server_warning

    message = reused_server_warning(model_path, prompt_style, port)
    if message:
        logger.warning("%s", message)


def _maybe_auto_spawn_server(
    capabilities: Any,
    lane_configs: dict[str, Any],
    logger: Any | None,
    *,
    sources_out: dict[str, str] | None = None,
    profile: str | None = None,
) -> dict[str, Any]:
    """Auto-spawn a llama-cpp-server subprocess and rewrite the infer lane.

    No-op (returns input unchanged) if any of:
    - MAXIM_AUTO_SPAWN_LLM_SERVER is explicitly '0'/'false'/'off'
    - no GPU detected (spawner only speeds up GPU inference in practice)
    - infer lane already has a remote_url set (user opted out via override)
    - infer lane has no profile (no model to serve)
    - llama_cpp.server isn't importable (user didn't install [llm-server])
    - resolving the profile to a GGUF file path fails or file doesn't exist
    """
    # Mutable globals live in _server_mod (llm_server.py) — single source of truth

    if _auto_spawn_ruled_out(capabilities):
        return lane_configs

    # Tier-based: primary inference tier is "large"; fall back to "infer"
    # for backward compat with custom lane_configs.
    _infer_tier = "large" if "large" in lane_configs else "infer"
    infer_cfg = lane_configs.get(_infer_tier)
    if infer_cfg is None or infer_cfg.remote_url or not infer_cfg.model_profile:
        return lane_configs
    # An explicit config placement opts the tier out of auto-spawn (this
    # implements the opt-out _apply_config_placements documents; two-lens
    # fold 2026-08-09). Without it, a placement lane whose primary is a
    # REMOTE peer could still trigger a pointless local spawn — and, post
    # served_n_ctx, stamp the LOCAL spawn's context onto the PEER's
    # provider entry: a confident false declaration in the exact failure
    # class this field exists to close.
    if getattr(infer_cfg, "placement", ()):
        return lane_configs

    # If the lane's assigned profile is a cloud profile (anthropic, openai,
    # gemini, etc.), there's no local GGUF to serve and auto-spawn is not
    # applicable. Skip BEFORE consulting MAXIM_LLM_PROFILE / persisted model
    # — the lane config is the explicit, current decision about what this
    # lane should do. Previously a stale persisted model from a prior
    # `maxim peer llm mistral-7b` swap could resurrect local auto-spawn
    # even after `--cloud-lane large claude-sonnet` explicitly routed to
    # Anthropic, wasting 120s of spawn startup on a model the lane won't
    # use. See cancellation.py / cli.py for the cloud-lane override path.
    if _lane_profile_is_cloud(infer_cfg, _infer_tier, logger):
        return lane_configs

    try:
        import llama_cpp.server  # noqa: F401
    except ImportError:
        if logger is not None:
            logger.warning(
                "Auto-spawn skipped: llama_cpp.server not installed. "
                "Run: pip install 'pymaxim[llm-server]' to enable local server spawning."
            )
        return lane_configs

    effective_profile = _auto_spawn_profile(infer_cfg, profile, logger)

    resolved_model = _auto_spawn_model(effective_profile, infer_cfg, logger)
    if resolved_model is None:
        return lane_configs
    model_path, prompt_style = resolved_model

    # Decide bind host + port from role
    try:
        from maxim.runtime.leader_mode import detect_role
    except Exception:

        class _Fallback:
            bind_host = "127.0.0.1"
            role = "solo"
            reason = "detect_role import failed"

        role_decision = _Fallback()
    else:
        role_decision = detect_role()

    try:
        port = int(os.environ.get("MAXIM_AUTO_SPAWN_PORT", "8100"))
    except ValueError:
        port = 8100

    # The key keys the server and the leader's own client (and reused servers).
    # Fail closed, OUTSIDE any broad except: a leader without a key raises.
    api_key = _server_key_for_role()

    # Singleton check (moved with its code, the harness-on-leader cascade it fixes: _existing_server_decision).
    existing_url = f"http://127.0.0.1:{port}/v1"
    decision = _existing_server_decision(existing_url, port, api_key, model_path, effective_profile, logger)
    if decision == "reuse":
        _warn_reused_chat_format(model_path, prompt_style, port, logger)
        return _route_to_reused_server(
            lane_configs, _infer_tier, infer_cfg, existing_url, port, api_key, effective_profile, sources_out, logger
        )

    try:
        from maxim.runtime.local_server_spawner import LocalServerSpawner
    except Exception:
        return lane_configs

    # api_key (loaded above) keys the server, every role's (#1314). Loopback for EVERY
    # role: the LeaderProxy (:8099) is a leader's only ingress (2026-10-14).

    # n_ctx precedence (peer_leader_flexibility_plan P4c):
    #   1. MAXIM_LLM_N_CTX  — explicit user override (--llm-n-ctx flag)
    #   2. MAXIM_AUTO_SPAWN_N_CTX — legacy env (kept for in-place upgrades)
    #   3. infer_cfg.n_ctx — value computed by detect_tiers/estimate_max_ctx
    #   4. 8192 — final fallback if none of the above resolved
    _cli_n_ctx = _safe_int_env("MAXIM_LLM_N_CTX", 0)
    _legacy_n_ctx = _safe_int_env("MAXIM_AUTO_SPAWN_N_CTX", 0)
    _tier_n_ctx = int(infer_cfg.n_ctx or 0)
    resolved_n_ctx = _cli_n_ctx or _legacy_n_ctx or _tier_n_ctx or 8192

    # Plan 3.6 R5: warn loudly if this (profile, n_ctx) combo will push VRAM
    # past the 95% spillover ratio. Observability only — does not override
    # the operator's n_ctx choice.
    _check_vram_spillover_risk(
        profile_name=effective_profile,
        resolved_n_ctx=resolved_n_ctx,
        vram_gb=float(getattr(capabilities, "vram_gb", 0.0) or 0.0),
        kv_quant_mode=str(getattr(infer_cfg, "kv_quant_mode", "") or "f16"),
        logger=logger,
    )

    chat_format = _auto_spawn_chat_format(model_path, prompt_style, infer_cfg.model_profile, role_decision.role, logger)
    if chat_format is None:
        return lane_configs
    spawner = LocalServerSpawner(
        model_path=model_path,
        chat_format=chat_format,
        port=port,
        bind_host="127.0.0.1",
        n_ctx=resolved_n_ctx,
        n_gpu_layers=infer_cfg.n_gpu_layers,
        api_key=api_key,
        kv_quant_mode=infer_cfg.kv_quant_mode,
    )
    timeout_s = _auto_spawn_timeout_s()
    if logger is not None:
        auth_note = " (auth=on)" if api_key else ""
        logger.info(
            "Auto-spawning llama-cpp-server (model=%s port=%d host=%s role=%s timeout=%ds)%s",
            Path(model_path).name,
            port,
            "127.0.0.1",
            role_decision.role,
            int(timeout_s),
            auth_note,
        )
    url = spawner.start(timeout_s=timeout_s)
    if url is None:
        if logger is not None:
            logger.warning("Auto-spawn failed; falling back to in-process inference")
        return lane_configs

    # Track active spawner for hot-swap via `maxim peer llm <model>`
    _server_mod.set_active_spawner(spawner)
    _server_mod._active_model = effective_profile
    _server_mod._llm_start_time = time.time()

    # A FRESH local spawn (vs the singleton-reuse path above) is the
    # cascade signature the harness preflight watches for: a sub-sim that
    # spawned its own large-tier server on the leader machine. Mark it
    # "tier_table" so _derive_decision_sources doesn't mislabel the
    # localhost remote_url as "config".
    if sources_out is not None:
        sources_out[_infer_tier] = "tier_table"

    # Rewrite the primary inference tier to point at the spawned server.
    # Auto-wire the API key for the leader's own client so local inference doesn't 401.
    out = dict(lane_configs)
    out[_infer_tier] = dataclasses.replace(
        infer_cfg,
        remote_url=url,
        remote_model=effective_profile,
        **_server_key_fields(infer_cfg, api_key, logger),
        # n_ctx leg 3 (2026-08-09): the server was JUST launched with
        # resolved_n_ctx — stamp the served value so _build_remote_backend
        # threads it into the lane provider entry + lane llm_config and the
        # PromptBudgeter's belief matches the server from first spawn
        # (previously only the hot-swap path propagated, via
        # router.update_provider_n_ctx; a fresh auto-spawn kept the profile
        # default → oversize prompts → llama-cpp HTTP 500 → _llm_unavailable).
        served_n_ctx=resolved_n_ctx,
    )

    return out


def _validate_swap_profile(profile: str) -> tuple[str, dict[str, Any]]:
    """Validate that ``profile`` can be swapped onto llama-cpp-server.

    Resolves the profile name, blocks cloud and non-llama_cpp backends,
    and confirms the profile is in the registry. Returns
    ``(resolved_name, profile_data)``. Raises ``ValueError`` on any
    client-side issue.
    """
    from maxim.models.language.config import get_profile, list_llm_profiles, normalize_llm_profile
    from maxim.models.language.router import LLAMA_CPP_PROVIDER_TYPES, normalize_provider_type

    resolved = normalize_llm_profile(profile)
    if not resolved:
        raise ValueError("Empty model name")

    profile_data = get_profile(resolved) or {}

    if profile_data.get("cloud"):
        raise ValueError(f"Profile '{resolved}' is a cloud provider — cannot run on llama-cpp-server")

    backend = profile_data.get("backend", "llama_cpp")
    # The router's spelling table, so a profile the router builds as llama.cpp is not refused here (#1659).
    if normalize_provider_type(backend) not in LLAMA_CPP_PROVIDER_TYPES:
        raise ValueError(f"Profile '{resolved}' uses {backend} backend — not compatible with llama-cpp-server")

    available = list_llm_profiles()
    if available and resolved not in available:
        raise ValueError(f"Unknown model profile: {profile}. Available: {', '.join(sorted(available))}")

    return resolved, profile_data


def _resolve_swap_target(resolved: str) -> tuple[Any, str]:
    """Resolve the LLMConfig + GGUF path for ``resolved`` profile.

    Raises ``ValueError`` if the profile fails to load and
    ``FileNotFoundError`` (with a copy-paste fix line) if the GGUF is
    not on disk.
    """
    from maxim.models.language.config import load_llm_config

    try:
        cfg = load_llm_config(profile_override=resolved)
        model_path = getattr(cfg, "model_path", "")
    except Exception as e:
        raise ValueError(f"Failed to resolve profile '{resolved}': {e}") from e

    if not model_path or not Path(model_path).is_file():
        raise FileNotFoundError(
            f"GGUF not found: {model_path}|Run on leader: python -m maxim.models.download --llm {resolved}"
        )
    return cfg, model_path


def _estimate_swap_n_ctx(cfg: Any, *, fallback: int = 8192) -> int:
    """Recompute n_ctx for a hot-swap target using current capabilities.

    ``cfg`` is the freshly-loaded ``LLMConfig`` for the swap target. We
    detect the running machine's VRAM, look up the profile's arch metadata,
    and ask :func:`estimate_max_ctx` for the largest viable context. Falls
    back to the profile's declared ``n_ctx`` (or ``fallback``) when the
    capability path can't produce a number — never returns 0.
    """
    try:
        from maxim.models.language.config import get_profile
        from maxim.runtime.capabilities import detect_compute_resources
        from maxim.runtime.lane_models import _lookup_fallback_nctx, estimate_max_ctx
    except Exception:
        return int(getattr(cfg, "n_ctx", 0) or fallback)

    profile_name = str(getattr(cfg, "profile", "") or "").strip()
    profile_data = (get_profile(profile_name) or {}) if profile_name else {}
    try:
        _, _, vram_gb, _ = detect_compute_resources()
    except Exception:
        vram_gb = 0.0

    formula_ctx = estimate_max_ctx(profile_data, vram_gb) if vram_gb > 0 else 0
    fallback_ctx = _lookup_fallback_nctx(profile_name, vram_gb) if profile_name else 0
    if formula_ctx > 0 and fallback_ctx > 0:
        n_ctx = min(formula_ctx, fallback_ctx)
    else:
        n_ctx = formula_ctx or fallback_ctx
    if n_ctx > 0:
        return n_ctx
    # Last resort: trust the profile's declared value, then the static fallback.
    declared = int(getattr(cfg, "n_ctx", 0) or 0)
    return declared if declared > 0 else fallback


def _check_vram_spillover_risk(
    profile_name: str,
    resolved_n_ctx: int,
    vram_gb: float,
    kv_quant_mode: str,
    logger: Any | None,
) -> None:
    """Emit a loud WARN if the spawning model will push VRAM past the spillover ratio.

    Plan 3.6 R5. Pure observability: does NOT lower ``resolved_n_ctx``, does
    NOT abort spawn. The operator made a choice (CLI flag, env var, tier
    estimator); our job is to make the consequence visible BEFORE they hit a
    30-50x slowdown.

    The threshold is deliberately static (95% of physical VRAM). If the math
    says the model fits but observed VRAM later shows otherwise, that's a
    signal the ``estimate_max_ctx`` headroom assumption (1.5 GB) is too low
    for this model class — capture it in lessons-learned, don't paper over
    it here.
    """
    if logger is None:
        return
    if not profile_name or resolved_n_ctx <= 0 or vram_gb <= 0:
        return
    try:
        from maxim.models.language.config import get_profile
        from maxim.runtime.lane_models import project_vram_usage
    except Exception:
        return

    profile_meta = get_profile(profile_name) or {}
    projection = project_vram_usage(
        profile_name,
        profile_meta,
        resolved_n_ctx,
        vram_gb,
        kv_quant_mode=kv_quant_mode or "f16",
    )
    if projection is None or not projection.spillover_risk:
        return

    # StructuredFormatter reads `extra={"event": ..., "data": {...}}` — flat
    # extra fields outside `data` are silently dropped from MAXIM_LOG_FILE
    # JSONL. Same class as feedback_structured_formatter_short_keys.md.
    logger.warning(
        "vram_spillover_risk: profile=%s n_ctx=%d projected=%.1fGB "
        "(weights=%.1f + kv=%.1f + headroom=%.1f) vs physical=%.1fGB. "
        "Recommended n_ctx=%d. Expect 5-30x slowdown once KV cache fills. "
        "Lower MAXIM_LLM_N_CTX or switch to a smaller profile.",
        projection.profile,
        projection.n_ctx,
        projection.projected_total_gb,
        projection.weights_gb,
        projection.kv_cache_gb,
        projection.headroom_gb,
        projection.physical_vram_gb,
        projection.recommended_n_ctx,
        extra={
            "event": "vram_spillover_risk",
            "data": {
                "profile": projection.profile,
                "n_ctx": projection.n_ctx,
                "projected_gb": projection.projected_total_gb,
                "weights_gb": projection.weights_gb,
                "kv_cache_gb": projection.kv_cache_gb,
                "headroom_gb": projection.headroom_gb,
                "physical_vram_gb": projection.physical_vram_gb,
                "recommended_n_ctx": projection.recommended_n_ctx,
            },
        },
    )


def _drain_in_flight_requests(deadline_s: float = 5.0, *, in_flight: Callable[[], int] | None = None) -> None:
    """Wait up to ``deadline_s`` seconds while ``in_flight()`` reports requests still being served.

    #1609: this polled the large lane's ``LaneMetrics.current_in_flight``, which nothing maintained, so it never
    waited. The caller now hands the count it owns (the LeaderProxy's); ``None`` waits for nothing.
    """
    import time as _time

    if in_flight is None:
        return
    deadline = _time.monotonic() + deadline_s
    while in_flight() > 0 and _time.monotonic() < deadline:
        _time.sleep(0.25)


def _stop_active_server(logger_obj: Any | None) -> None:
    """Stop the currently-active llama-cpp-server (if any) and clear globals."""
    if _server_mod._active_spawner is not None:
        if logger_obj is not None:
            logger_obj.info("LLM swap: stopping current server (model=%s)", _server_mod._active_model)
        _server_mod._active_spawner.stop()
        _server_mod.set_active_spawner(None)
        _server_mod._active_model = None


def _swap_key() -> str:
    """The key a hot-swapped server is spawned with: the RUNNING server's (#1314 review). The proxy's key, the lane
    client's key and every peer's were fixed when that server started, so a swap must not pick up a key rotated
    since (the new server would 401 them all until a restart). With no server this process started there is
    nothing to swap: refuse rather than spawn beside a server started elsewhere."""
    from maxim.exceptions import LLMSwapRefused

    spawner = _server_mod._active_spawner
    key = getattr(spawner, "_api_key", None) if spawner is not None else None
    if not key:
        raise LLMSwapRefused(
            "no llama-cpp-server started by this process to swap (the one serving was started elsewhere); "
            "restart maxim with the new model instead"
        )
    return str(key)


def _start_swap_server(
    *,
    cfg: Any,
    model_path: str,
    chat_format: Any,
    api_key: str,
    port: int,
    logger_obj: Any | None,
) -> tuple[Any, float, int]:
    """Spawn a fresh LocalServerSpawner for the swap target.

    Returns ``(spawner, startup_s, n_ctx)``. Raises ``RuntimeError`` if
    the server fails to become ready in 120s.
    """
    import time as _time

    from maxim.runtime.local_server_spawner import LocalServerSpawner

    # Loopback for every role: the LeaderProxy is the only network ingress.
    bind_host = "127.0.0.1"

    # P4c: re-run estimate_max_ctx for the swap target so a hot-swap from
    # qwen-14b → mistral-7b on a 16 GB card doesn't accidentally inherit
    # the previous model's tight 4096 budget (or vice versa). The CLI
    # override (MAXIM_LLM_N_CTX) wins if set; otherwise we recompute from
    # current capabilities + the swap target's arch metadata.
    _cli_n_ctx = _safe_int_env("MAXIM_LLM_N_CTX", 0)
    if _cli_n_ctx > 0:
        n_ctx = _cli_n_ctx
    else:
        n_ctx = _estimate_swap_n_ctx(cfg, fallback=8192)
    spawner = LocalServerSpawner(
        model_path=model_path,
        chat_format=chat_format,
        port=port,
        bind_host=bind_host,
        n_ctx=n_ctx,
        n_gpu_layers=cfg.n_gpu_layers,
        api_key=api_key,
        kv_quant_mode=getattr(cfg, "kv_quant_mode", "f16"),
    )

    if logger_obj is not None:
        logger_obj.info(
            "LLM swap: starting %s (port=%d, n_ctx=%d)",
            Path(model_path).name,
            port,
            n_ctx,
        )

    t0 = _time.time()
    url = spawner.start(timeout_s=120.0)
    startup_s = round(_time.time() - t0, 1)
    if url is None:
        raise RuntimeError(
            f"Server failed to start for model '{Path(model_path).name}'. "
            "Check GPU memory — the model may be too large."
        )
    return spawner, startup_s, n_ctx


def swap_llm_server(
    profile: str, logger: Any | None = None, *, in_flight: Callable[[], int] | None = None
) -> dict[str, Any]:
    """Hot-swap the llama-cpp-server to a different model.

    Called by LeaderProxy's /v1/admin/llm-swap endpoint.  Stops the current
    server, resolves the new profile to a GGUF path, and starts a fresh
    LocalServerSpawner.

    ``in_flight`` (#1609): how many requests are still being served on the old server, polled before it is
    stopped (the LeaderProxy passes ``_ProxyHandler.upstream_in_flight``). ``None`` is no evidence: nothing is
    waited for.

    Returns a result dict consumed by the admin endpoint.
    Raises ValueError for client errors (400-level), ``maxim.exceptions.LLMSwapRefused`` (and its
    ``LLMSwapInProgress``) for a refusal the operator can act on (409, #1408), and any other RuntimeError for
    server errors (500-level).
    """
    from maxim.exceptions import LLMSwapInProgress

    # Validate + resolve target before touching any globals
    resolved, _profile_data = _validate_swap_profile(profile)

    # Acquire swap lock (non-blocking — reject concurrent swaps)
    if not _swap_lock.acquire(blocking=False):
        raise LLMSwapInProgress("LLM swap already in progress")

    try:
        # Same model = no-op
        if (
            _server_mod._active_model
            and _server_mod._active_model == resolved
            and _server_mod._active_spawner is not None
            and _server_mod._active_spawner.is_running
        ):
            return {"status": "already_running", "model": resolved}

        cfg, model_path = _resolve_swap_target(resolved)

        # Determine port and API key (reuse current config)
        try:
            port = int(os.environ.get("MAXIM_AUTO_SPAWN_PORT", "8100"))
        except ValueError:
            port = 8100

        api_key = _swap_key()

        previous_model = _server_mod._active_model or "none"

        # Before the running server stops: a model no chat format fits is refused while the old one serves (#2071).
        from maxim.runtime.server_chat_format import resolve_server_chat_format

        chat_format = resolve_server_chat_format(model_path, cfg.prompt_style)

        _drain_in_flight_requests(deadline_s=5.0, in_flight=in_flight)
        _stop_active_server(logger)

        spawner, startup_s, n_ctx = _start_swap_server(
            cfg=cfg,
            model_path=model_path,
            chat_format=chat_format,
            api_key=api_key,
            port=port,
            logger_obj=logger,
        )

        _server_mod.set_active_spawner(spawner)
        _server_mod._active_model = resolved
        _server_mod._llm_start_time = time.time()
        _write_persisted_model(resolved)

        # Update the LLM router's cached n_ctx so context_window_routing
        # uses the new model's context window, not the startup value.
        # Without this, hot-swapping from a 4k model to a 32k model
        # still rejects requests that would fit in the new window.
        try:
            swapped_base_url = f"http://127.0.0.1:{port}/v1"
            for router in _find_active_routers():
                # "local" covers plain local-backend routers (providers
                # synthesized by normalize_providers). Lane routers key the
                # spawned server as "lane-<tier>" with a base_url at the
                # swapped port — for those, the literal "local" key is a
                # silent no-op (two-lens fold 2026-08-09): also refresh
                # every provider entry actually pointing at this server so
                # the served declaration survives a cross-model swap.
                router.update_provider_n_ctx("local", n_ctx)
                for _pkey, _pcfg in getattr(router, "_providers", {}).items():
                    if isinstance(_pcfg, dict) and str(_pcfg.get("base_url", "")) == swapped_base_url:
                        router.update_provider_n_ctx(_pkey, n_ctx)
                if logger is not None:
                    logger.info("LLM swap: updated router n_ctx to %d", n_ctx)
        except Exception as e:
            logger.debug("Could not update router n_ctx after swap: %s", e)

        return {
            "status": "swapped",
            "model": resolved,
            "model_path": model_path,
            "port": port,
            "n_ctx": n_ctx,
            "startup_s": startup_s,
            "previous_model": previous_model,
        }
    finally:
        _swap_lock.release()


def _server_key_for_role() -> str:
    """The key this process's llama-cpp-server is spawned with: a leader's mesh key, read
    fail-closed (``require_leader_key`` raises ``LeaderKeyError``), or for any other role the
    per-host local server key, created when missing (``ensure_local_server_key`` raises
    ``LocalServerKeyError``). Never None: every spawned server requires a key (#1314).

    The ONE place spawn and reuse decide it, through ``role.resolved_role`` (the exported
    ``MAXIM_ROLE`` in a CLI process, the same detection in a Python-API process). A hot-swap
    reuses the running server's key (``_swap_key``), so it never comes up under a different key.
    """
    from maxim.runtime.role import resolved_role
    from maxim.tunnel.keys import ensure_local_server_key, require_leader_key

    if resolved_role()[0] != "leader":
        return ensure_local_server_key()
    return require_leader_key()


def _fallback_banner_line(manager: "LaneBackendManager") -> str:
    """What serves model calls when the primary lane has no model (a GPU-less box, #1781): the run sites' fallback
    router (``build_run_router`` through ``consented_router``), whose model ``load_llm_config`` names. Reads config
    only; ``api``/``create``/server mode build no fallback and refuse instead."""
    try:
        model = fallback_router_profile(manager.profile_override)
    except Exception as e:  # noqa: BLE001 -- a banner line must not fail the build; the router build reports it
        logger.debug("fallback model unresolved for the lane banner: %s", e)
        return f"no {PRIMARY_LANE_TIER} lane: model calls go to the fallback router (model unresolved)"
    if model is None:
        return f"no {PRIMARY_LANE_TIER} lane and the LLM is disabled: no model serves calls"
    return f"no {PRIMARY_LANE_TIER} lane: model calls go to the fallback router ({model})"


def _print_lane_banner(manager: "LaneBackendManager") -> None:
    """Emit a compact banner showing per-lane backend assignments.

    Logged at INFO level so users see which backend each lane is using —
    answers "is it really talking to my server?" at a glance. CLI users
    with default verbosity (>=1) see this; library users can suppress
    via ``logging.getLogger("maxim").setLevel(logging.WARNING)``.
    """
    from maxim.runtime.leader_report import printable_model

    info = manager.describe()
    lines = [" " + "─" * 62, "  Maxim LLM lanes"]
    for lane, data in info.items():
        kind = data["kind"]
        if kind == "local":
            profile = data["profile"] or "(no LLM)"
            device = data["device"]
            descr = f"local   {profile} ({device})" if data["profile"] else "(no LLM)"
        else:
            placement = manager._configs[lane].placement
            if kind == "cloud" and placement:  # not the lane's URL (a leader's) nor its own (it can hold a credential)
                descr = f"{kind:<7} {printable_model(placement[0].model)}"
            else:
                descr = f"{kind:<7} {data['remote_url'] or '?'}"
        if lane not in SERVED_LANE_TIERS:  # configured, but no call uses it, so its model is never readied (#1781)
            descr += "  [unused: no consumer]"
        lines.append(f"  {lane:<7} {descr}")
    if manager.serves_through_fallback():  # no primary backend was built: the run's fallback router serves (#1781)
        lines.append(f"  {_fallback_banner_line(manager)}")
    # Owner-requested startup truth (2026-08-03): when NOTHING in the config
    # can bill a cloud call, say once that cost tracking is inert — instead
    # of a "Missing pricing" WARNING on every local call. MUST use the
    # fail-closed billing-surface predicate, not has_cloud_placement():
    # a cloud profile with no URL (--llm claude-sonnet) derives a LOCAL
    # placement, and printing "disabled" on the highest-spend path is the
    # exact lie the two-lens review caught.
    if not manager.has_cloud_billing_surface():
        # "no cloud billing configured", not "local models only" — a peer
        # tunnel lane (self-hosted on your own hardware) is unmetered but
        # not "local", and the 2026-08-04 live log printed the old wording
        # right under a self-hosted tunnel URL.
        lines.append("  Cost tracking disabled (no cloud billing configured)")
    lines.append(" " + "─" * 62)
    logger.info("\n".join(lines))


__all__ = ["LaneBackendManager", "BackendGateError", "build_primary_router"]
