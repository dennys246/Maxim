"""Whether the large lane can use a saved cloud model although a mesh leader is configured, and what to do about it.

The one rule behind the router build's warning, ``maxim doctor`` and ``maxim peer show``. It asks the functions the
router build itself uses (tier detection, llm.json's ``tiers``, ``load_llm_config``) which model runs when the leader is
not used. ``tests/unit/test_leader_report.py`` compares the answer with the router that is really built. Nothing is
written, spawned or downloaded, and no network is used.

Not reported, because the user asked for it: a model chosen for this run (``--llm``, an exported ``MAXIM_LLM_PROFILE``,
``--cloud-lane``) and a cloud entry behind another one in a saved placement (a fallback).
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import replace
from typing import TYPE_CHECKING, Any, NamedTuple

if TYPE_CHECKING:
    from maxim.runtime.capabilities import RuntimeCapabilities
    from maxim.runtime.config_loader import MaximConfig

logger = logging.getLogger(__name__)

_UNNAMED = "model not named"


class CloudOverLeader(NamedTuple):
    """A cloud model the large lane can use although a leader is configured."""

    model: str
    named_in: str  # "config.json" or "llm.json"
    fix: str  # completes "If you meant to use only the leader, ..."


def cloud_model_over_leader(
    config: MaximConfig, capabilities: RuntimeCapabilities | None = None
) -> CloudOverLeader | None:
    """The saved cloud model the large lane can use although a leader is configured, or None: a cloud ``placement``
    wins over the leader (except where the GPU-less default replaces both), and any other cloud model wins or takes over
    when the leader is down.

    Releases up to 1.3.6 left this state when a leader was chosen after a cloud setup. Choosing cloud after a leader
    writes the same file, so nothing can repair it without asking. The leader may come from the environment.

    Raises for settings that cannot be read; :func:`cloud_report` does not."""
    from maxim.models.language.config import llm_json_choices
    from maxim.runtime.config_loader import resolve_setting
    from maxim.runtime.lane_backends import CPU_DEFAULT_PROFILE, cpu_default_exported

    if not resolve_setting("lanes.large.remote_url", config=config)[0]:
        return None
    # The GPU-less default is exported too, but nobody asked for it: it is the model that runs without the leader.
    cpu_default = cpu_default_exported()
    if (_operator_export("MAXIM_LLM_PROFILE") and not cpu_default) or os.environ.get(
        "MAXIM_CLOUD_LANE_LARGE_MODEL", ""
    ).strip():
        return None
    in_llm_json = llm_json_choices()
    enabled = _llm_enabled(config, in_llm_json.enabled)
    switch = _cloud_switch(config)
    if enabled is False or switch is False:
        return None
    saved = config.llm.profile or (CPU_DEFAULT_PROFILE if cpu_default else None)
    placement = config.lanes.large.placement
    if saved == CPU_DEFAULT_PROFILE and cpu_default and placement and placement[0].origin == "peer":
        return None  # the default leaves a leader's placement in place (``lane_backends._outranks_cpu_default``)
    # A saved model that is not a cloud profile, by full name or short name (``profile_cloud_flag``, the reading
    # ``_apply_local_llm_override`` uses since #2075), replaces the placement's first entry, so that model decides below.
    if placement and (saved is None or _is_cloud_profile(saved)):
        if placement[0].origin != "cloud":
            return None
        return CloudOverLeader(printable_model(saved or placement[0].model), "config.json", _set_up_again())
    if not enabled or not (in_llm_json.cloud_enabled if switch is None else switch):
        return None  # before the hardware is looked at: the usual case
    # Exported by a router build, not by doctor. "" when nobody chose one: an earlier build's export is not read.
    backend = _operator_export("MAXIM_LLM_BACKEND") or _setting(config, "llm.backend") or ""
    model = _cloud_model_without_the_leader(saved, in_llm_json.model, backend, capabilities)
    if model is None:
        return None
    if saved is not None and _is_cloud_profile(saved):
        return CloudOverLeader(model, "config.json", _set_up_again())
    # Here a placement hides the leader too, so with the cloud off nothing would answer.
    fix = _set_up_again() if cpu_default and placement else switch_cloud_off()
    return CloudOverLeader(model, "llm.json", fix)


def cloud_report(config: MaximConfig, capabilities: RuntimeCapabilities | None = None) -> CloudOverLeader | None:
    """:func:`cloud_model_over_leader` for the three places that print it. A warning must not stop a run or a command,
    so a settings file that cannot be read gives no report here: its own check says what is wrong with it."""
    try:
        return cloud_model_over_leader(config, capabilities)
    except Exception as e:
        logger.debug("cloud-over-leader check skipped: %s", type(e).__name__)
        return None


def _operator_export(name: str) -> str:
    """The value of an environment variable the operator set, or "" when it is unset or Maxim exported it itself."""
    from maxim.runtime.lane_backends import exported_by_maxim

    return "" if exported_by_maxim(name) else os.environ.get(name, "").strip()


def _setting(config: MaximConfig, field_path: str) -> Any | None:
    """The operator's value, from the environment, then ``config``; None when neither sets it. A value Maxim exported
    is a copy of an earlier config.json, so ``config`` is read instead."""
    from maxim.runtime.config_loader import _FIELD_TO_ENV, _read_from_config, resolve_setting

    if _operator_export(_FIELD_TO_ENV[field_path]):
        return resolve_setting(field_path, config=config)[0]
    return _read_from_config(config, field_path)


def _llm_enabled(config: MaximConfig, in_llm_json: bool | None) -> bool | None:
    """The LLM's on/off switch as ``load_llm_config`` reads it: an exported value counts in all its spellings, and one
    that is no boolean leaves llm.json's."""
    from maxim.models.language.config import _as_bool

    exported = _operator_export("MAXIM_LLM_ENABLED")
    saved = _as_bool(exported) if exported else _setting(config, "llm.enabled")
    return in_llm_json if saved is None else saved


def _cloud_switch(config: MaximConfig) -> bool | None:
    from maxim.models.language.config import cloud_switch

    if _operator_export("MAXIM_LLM_CLOUD_ENABLED"):
        return cloud_switch()  # its spellings, and "off" for one that cannot be read
    return _setting(config, "cloud.enabled")


def _cloud_model_without_the_leader(
    saved: str | None, llm_json_model: str | None, backend: str, capabilities: RuntimeCapabilities | None
) -> str | None:
    """The cloud model this machine calls when the large lane has no leader, or None."""
    from maxim.models.language.config import LLMConfig, load_llm_config

    model = saved or _large_lane_model(capabilities) or llm_json_model
    # Always named: without a name load_llm_config reads the environment, where an earlier build's export may be.
    llm_config = load_llm_config(profile_override=model or LLMConfig().profile, backend_override=backend)
    called = _cloud_provider_model(llm_config)
    if called is None:
        return None
    # A model named by a profile is reported by that name; one from llm.json's ``providers`` by its own.
    return printable_model(called if llm_config.providers else model or called)


def printable_model(model: str | None) -> str:
    """A model's name for the user, never an address: one can hold a credential, with a scheme or without."""
    name = str(model or "").strip()
    return name if name and not re.search(r"://|:.*@", name) else _UNNAMED


def _large_lane_model(capabilities: RuntimeCapabilities | None) -> str | None:
    """The model of the large lane that the hardware or llm.json's ``tiers`` picks, as ``build_primary_router`` does;
    None when neither does and llm.json's own model is served."""
    from maxim.runtime.lane_backends import _capabilities_or_detected, _profile_has_local_file
    from maxim.runtime.lane_models import (
        _pick_infer_profile_with_ctx,
        apply_tier_config_overrides,
        detect_tiers,
        require_valid_llm_sections,
    )
    from maxim.runtime.worker_pool import LaneConfig

    capabilities = _capabilities_or_detected(capabilities)
    lanes = detect_tiers(capabilities, profile_available=_profile_has_local_file)
    if "large" in lanes:
        # detect_tiers prefers an exported model. Here none is the operator's, so one can only be an earlier build's.
        picked, _n_ctx = _pick_infer_profile_with_ctx(capabilities.vram_gb, profile_available=_profile_has_local_file)
        lanes["large"] = replace(lanes["large"], model_profile=picked)
    # The build adds this lane for the leader's URL when the hardware gives none.
    lanes.setdefault("large", LaneConfig(name="large", max_workers=1, requires_gpu=False))
    tiers, _functions = require_valid_llm_sections()
    if tiers:
        lanes = apply_tier_config_overrides(lanes, tiers, vram_gb=getattr(capabilities, "vram_gb", None))
    return lanes["large"].model_profile


def _cloud_provider_model(llm_config: Any) -> str | None:
    """The model of the first cloud provider the router would dispatch to (``LLMRouter._provider_order`` and
    ``_sends_to_cloud``), or None."""
    from maxim.models.language.cloud_dispatch import ANTHROPIC_TYPES, OPENAI_TYPES, normalize_providers
    from maxim.models.language.router import normalize_provider_type

    providers = normalize_providers(llm_config)
    priority = (llm_config.routing or {}).get("provider_priority")
    order = [key for key in priority if key in providers] if priority and isinstance(priority, list) else providers
    for provider in (providers[key] for key in order):
        kind = normalize_provider_type(provider.get("type") or provider.get("backend") or llm_config.backend)
        if kind in ANTHROPIC_TYPES | OPENAI_TYPES and not provider.get("allow_local_endpoints", False):
            return str(provider.get("model") or _UNNAMED)
    return None


def _is_cloud_profile(profile: str) -> bool:
    """Whether config.json's model is itself the cloud one, so that setting the leader up again clears it."""
    from maxim.models.language.config import profile_cloud_flag

    return profile_cloud_flag(profile) is True


def _set_up_again() -> str:
    from maxim.models.language.config import llm_json_choices

    fix = "set the leader up again in the console, or run: maxim peer connect <url>"
    if llm_json_choices().cloud_enabled or _operator_export("MAXIM_LLM_CLOUD_ENABLED"):
        # setting it up again changes config.json only
        fix += " (then run maxim doctor again: cloud models are also switched on outside config.json)"
    return fix


def switch_cloud_off() -> str:
    first = ""
    if os.environ.get("MAXIM_CLOUD_FALLBACK_MODEL", "").strip():  # the flag exports the switch below
        first = "leave out --cloud-fallback, then "
    elif _operator_export("MAXIM_LLM_CLOUD_ENABLED"):
        first = "unset MAXIM_LLM_CLOUD_ENABLED, then "
    return f"{first}turn cloud models off: maxim config set cloud.enabled false"
