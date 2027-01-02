"""Instance-level operator config loader (C1 of config_unification.md).

Reads ``~/.config/maxim/config.json`` and exposes a typed
:class:`MaximConfig` dataclass plus the :func:`resolve_setting`
precedence chain that absorbs ~22 daily-use ``MAXIM_*`` env vars onto
a single source of truth.

The directory comes from :func:`maxim.utils.paths.maxim_config_dir` —
XDG on POSIX, ``%APPDATA%\\maxim\\`` on Windows. Same directory as
``peer.yml`` / ``mesh.yml`` / ``profiles.yml`` per CLAUDE.md's
"declarative config layer" invariant.

Precedence (CLI > env > config > default) is exposed via
:func:`resolve_setting`. The function logs at INFO on convergence
(both env and config set to the same value — operator's two-sources-
of-truth confusion is the bug class to surface) AND at WARNING on
divergence (env shadows config with a different value).

Schema versioning (CC1): every ``config.json`` written by Maxim carries
``"_format_version"`` at root (``CONFIG_FORMAT_VERSION``, ``"1.1"`` since #856). The file is
CLI-canonical (the ``maxim config`` verbs are the operator's primary
path; hand-edit is the escape hatch), so CC1 applies. This is the
intentional divergence from ``profiles.yml`` (hand-edit-canonical, no
``_format_version``) discussed in config_unification.md's
"Schema versioning" subsection.

Pre-implementation two-lens review fold (2026-06-01) anchors:

- C-1: ``_env_is_set`` rejects empty-string env vars as unset
- C-2: ``_coerce_*`` uses the pinned truthy/falsy/range table
- CR3: ``resolve_setting`` logs convergence AND divergence
- I-3 / IM3: ``_validate_api_key_ref`` rejects inline strings at load time
- I-4: ``_warned_envs`` module set fires the deprecation INFO once per startup
- I-6 / IM4: ``_parse_config_dict`` ties unknown-key handling to ``_format_version``
- IM1: every section dataclass declares its CC3 path in its docstring
- N1: ``_format_version`` is the first field of :class:`MaximConfig`
"""

from __future__ import annotations

import re

import json
import logging
import math
import os
import threading
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Literal, NoReturn

from maxim.exceptions import ConfigDirUnreadable, ConfigLockHeld, ConfigurationError, PeerYmlMigrationUnavailable
from maxim.utils.paths import maxim_config_dir

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Schema constants (FROZEN at 1.0)
# ─────────────────────────────────────────────────────────────────────────────

CONFIG_FORMAT_VERSION: str = "1.8"
"""The config.json format version. Bumped per CC1 on shape changes AND on changes
to what a key means: minor for additive fields or meanings (an older build reading
a future minor tolerates the keys it does not know, with a warning), major (2.0)
for removed or renamed fields (loader migration required).

History: 1.0 inaugural; 1.1 (#856) covers the ``console``, ``tools``,
``sim`` and ``memory`` sections, which shipped under 1.0 so an older
build refused them; 1.2 (2026-10-01) changes what a key MEANS, not the
schema: a key present is a value the operator set (``maxim config set``,
a setup verb, a hand edit), and the writer persists exactly those keys.
A file stamped below 1.2 is a full dump whose intent is unknowable, so it is
read by "value != default" until it is rewritten (see
:func:`explicit_paths_of`); 1.3 (2026-10-14) adds ``proxy.allow_remote_update``
(remote update stopped being on by default for leaders); 1.4 (2026-10-30) adds ``console.stop_budget_s`` (the
console's bounded stop, #1438); 1.5 (2026-11-03) adds ``llm.offline`` (the atonia gate's offline latch, #1315
item 10); 1.6 (2026-12-06) adds the ``voice`` section, ``voice.max_actions_per_minute`` (the voice-turn gate's rate
cap, #1729); 1.7 (2026-12-17) adds ``sim.aut_turn_wait_for_park`` (B4 prereq 4: a turn bounded by action, not time);
1.8 (2026-12-21) adds the ``doctor`` section, ``doctor.advisory_check`` (the published-advisory check's off switch,
#1295).
Every field path is pinned per version in
``tests/fixtures/config_schema_by_version.json``, and how each version
resolves in ``tests/fixtures/config_resolution_by_version.json``; a change
of either without a bump fails ``tests/unit/test_config_format_version_856.py``."""

# The first format whose keys are the operator's choices (keys present = explicit).
SPARSE_FORMAT_SINCE: tuple[int, int] = (1, 2)

# ``sim.aut_turn_timeout_s`` is CLAMPED to this range, never refused; the B4 fence's pins check equates its own copy to
# these (scripts/_b4_fence.py::AUT_TURN_TIMEOUT_CLAMP, pinned by tests/unit/test_b4_prereq4_stamps.py), because a pin
# outside it would be clamped silently.
AUT_TURN_TIMEOUT_MIN_S: float = 5.0
AUT_TURN_TIMEOUT_MAX_S: float = 1800.0
_VALID_ROLES: frozenset[str] = frozenset({"leader", "peer", "solo"})
_VALID_BACKENDS: frozenset[str] = frozenset({"llama_cpp", "pytorch"})
_VALID_REDACTION_POLICIES: frozenset[str] = frozenset({"standard", "relaxed", "strict"})
# Retention models (memory-strength plan). ``access_based`` is today's default and stays it until
# the plan's Phase 5 earns the flip. ``strength`` (the Bjork model) joins this set in Phase 2c-3,
# with the strategy itself -- a name accepted here but unimplemented in the store would be taken
# and then crash at the first consolidation.
_VALID_MEMORY_STRATEGIES: frozenset[str] = frozenset({"access_based", "importance_based", "composite", "strength"})
LANE_TIER_NAMES: tuple[str, ...] = ("large", "medium", "small")
"""The lane tiers, largest first. FROZEN (the removed ``infer``/``review``/``record`` names stay removed). Defined in
this leaf module, which ``runtime/lane_models.py`` (the llm.json ``tiers`` validation) imports it from (#1601)."""
_VALID_TIER_NAMES: frozenset[str] = frozenset(LANE_TIER_NAMES)
PRIMARY_LANE_TIER: str = "large"
"""The lane tier whose router ``runtime/lane_backends.py::build_primary_router`` returns (#1781)."""
SERVED_LANE_TIERS: frozenset[str] = frozenset({PRIMARY_LANE_TIER})
"""The lane tiers a consumer resolves, which today is the primary tier alone (#1781, owner decisions 2026-11-23 and
2026-12-01). ``build_primary_router`` returns ``manager.get_backend(PRIMARY_LANE_TIER)``, and nothing in ``src/`` or
``scripts/`` calls ``LaneBackendManager.get_backend_for_function``, ``WorkerPool.submit_function`` or
``set_function_router``, so the medium and small lanes serve no model call. So the router build checks, downloads and
probes only these tiers (``lane_backends._ensure_lane_profiles_available``, ``_validate_remote_urls``), ``--cloud-lane``
and ``MAXIM_CLOUD_LANE_<TIER>_MODEL`` are refused for any other tier (``exceptions.CloudLaneUnserved``), and
``maxim doctor`` judges readiness by them. The medium and small config entries stay valid; giving those tiers a real
consumer is a later design question, and wiring one means adding its tier here.

The asymmetry, named on purpose: ``config.json`` ``lanes.medium|small`` with a ``placement`` (CLOUD, PEER
or LOCAL) or a ``remote_url`` is still accepted (the entries stay valid) and never called, while ``--cloud-lane medium|small`` is
refused. Such a placement takes no ``MAXIM_MAX_CLOUD_LANES`` slot (``lane_backends._apply_config_placements``), counts
for no billing (``LaneBackendManager.has_cloud_billing_surface``, which checks the fallback router's model instead when
the primary lane has none: ``lane_backends.fallback_router_profile``), and ``maxim doctor`` shows a WARN row for it
("configured with no consumer", ``doctor/checks.py::_unserved_lane_rows``)."""

# C-2 fold: canonical truthy/falsy sets. Match the existing
# MAXIM_DISABLE_CLUSTER_BIAS_ANNOTATION parser + the leader-UX PR's
# profile-loader. Empty string is rejected by `_env_is_set` before
# coercion runs.
_TRUTHY: frozenset[str] = frozenset({"1", "true", "yes", "on"})
_FALSY: frozenset[str] = frozenset({"0", "false", "no", "off"})


# ─────────────────────────────────────────────────────────────────────────────
# Section dataclasses (CC3 path declarations per IM1 fold)
# ─────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class LLMConfigSection:
    """LLM core settings.

    SHAPE-FROZEN at 1.0 (CC3) — path (b) per config_unification.md IM1
    fold. ``backend`` is a frozen enum surface; an ``extra:`` dict
    would dilute typed validation. Adding ANY field, optional or not,
    bumps CONFIG_FORMAT_VERSION's minor (an older build refuses an unknown
    key in a same-version file, #856); removing or renaming one is a 2.0 break.
    """

    enabled: bool = True
    profile: str | None = None
    n_ctx: int = 8192
    backend: Literal["llama_cpp", "pytorch"] = "llama_cpp"
    auto_download: bool = False
    # Prompt-budget knobs (P21, sandbox plan; 2026-09-04). They shipped under
    # 1.0 without a bump, which #856 corrected (1.1). Both `None`
    # = built-in behaviour: the mode's own ``max_response_tokens`` (512 for
    # the agent loop's ModeInfo) and the PFC deliberation cap of 3 cycles in
    # sim / 2 live. ``max_response_tokens`` is at once the agent loop's
    # per-call ``max_tokens`` and the budgeter's reserve, so lowering it also
    # widens the prompt budget (it does NOT touch the router's direct
    # ``_complete_text`` callers, which read the legacy ``MAXIM_LLM_MAX_TOKENS``
    # / ``LLMConfig.max_tokens``); ``deliberation_max_cycles=1`` makes every
    # turn a single LLM call (the sandbox's latency lever). The cycle cap is a
    # loop knob, not a backend property; it lives under ``llm`` because
    # ``MaximConfig`` is shape-frozen and no loop section exists. Both are
    # read when a loop starts (``maxim serve`` needs a restart to pick up a
    # change).
    max_response_tokens: int | None = None
    deliberation_max_cycles: int | None = None
    # Offline (#1315 item 10, config 1.5): the CLI and every api build engage ``maxim._offline`` first, and the router
    # then runs in-process lanes only. No env alias (``MAXIM_OFFLINE`` is the latch's own, read by ``maxim``), and it
    # is a security field: ``maxim config downgrade`` warns when it drops it, because the older build runs online.
    offline: bool = False


_LANE_TIER_DECLARED_FIELDS: frozenset[str] = frozenset(
    {"remote_url", "remote_model", "remote_api_key_ref", "timeout_s", "placement"}
)

_VALID_PLACEMENT_ORIGINS: frozenset[str] = frozenset({"local", "cloud", "peer"})

_LANE_TIER_PLACEMENT_DECLARED_FIELDS: frozenset[str] = frozenset({"origin", "model", "url", "api_key_ref", "timeout_s"})


@dataclass(frozen=True)
class LaneTierPlacement:
    """One declarative provider candidate for a lane tier (config.json).

    The declarative twin of the runtime ``worker_pool.ProviderPlacement``: it
    carries an **unresolved** ``api_key_ref`` (file path or ``keyring:`` URI)
    that is resolved into ``ProviderPlacement.api_key`` when the lane is built —
    deliberately split so "ref" never names a resolved value (mirrors
    ``LaneTierConfig.remote_api_key_ref`` → ``LaneConfig.remote_api_key``).

    ESCAPE-HATCH at 1.0 (CC3) — path (a). ``extra`` gathers forward-growth
    metadata; ``__post_init__`` rejects keys that collide with declared fields.
    ``origin`` is one of ``"local"`` / ``"cloud"`` / ``"peer"``. Both the origin
    value AND field-coherence (PEER needs url, LOCAL needs model, CLOUD needs
    url-or-model — the single rule set in
    ``worker_pool.validate_placement_coherence``) are enforced at parse time
    (``_parse_lane_tier_placement``) with JSON context, so an incoherent
    config.json placement fails loud at load.
    """

    origin: str
    model: str | None = None
    url: str | None = None
    api_key_ref: str | None = None
    timeout_s: float | None = None
    extra: dict[str, Any] = field(default_factory=dict, hash=False, compare=False)

    def __post_init__(self) -> None:
        collisions = _LANE_TIER_PLACEMENT_DECLARED_FIELDS & set(self.extra.keys())
        if collisions:
            raise ConfigurationError(
                f"LaneTierPlacement: extra dict contains key(s) that collide "
                f"with declared fields: {sorted(collisions)}. extra is for "
                f"forward-growth additive metadata only."
            )


@dataclass(frozen=True)
class LaneTierConfig:
    """Per-tier remote routing.

    ESCAPE-HATCH at 1.0 (CC3) — path (a) per config_unification.md IM1
    fold. The only section type where (a) is genuinely right:
    ``remote_url`` / ``remote_model`` / ``remote_api_key_ref`` are
    likely to grow forward (``remote_health_path``,
    ``remote_timeout_s``, ``remote_routing_weight``, ...).

    ``extra`` values MUST be JSON-serializable (str/int/float/bool/None
    plus nested list/dict only) per CC3 — ndarray/datetime raise at
    persist time. Producers prefer declared fields; ``extra`` is for
    genuinely additive metadata only. The ``hash=False, compare=False``
    spec is load-bearing per CC3 escape-hatch rules.

    **Post-implementation Architecture #4 fold:** the escape-hatch
    ``extra`` dict must NOT contain keys that collide with declared
    fields (``remote_url``, ``remote_model``, ``remote_api_key_ref``).
    Without this guard, the C2 writer's ``_serialize_for_json`` step
    would silently shadow declared fields on round-trip. Push the
    invariant into the type via ``__post_init__`` so a malformed
    LaneTierConfig is rejected at construction time, not at write
    time. Mirrors CLAUDE.md's "push silent-no-op invariants into
    types, not helpers" discipline.
    """

    remote_url: str | None = None
    remote_model: str | None = None
    remote_api_key_ref: str | None = None
    # llm_timeout_scalability.md Stage 2: per-tier read timeout for the
    # inference HTTP call. ``None`` → backend default
    # (``_MaximPeerBackend`` 300s, ``_OpenAIBackend`` 60s). Set explicitly
    # for large self-hosted lanes running 30B+ models where defaults
    # under-provision the wait window (qwen2.5-32b on Mac Mini can hit
    # 150s+ TTFT on growing-context prompts). Resolved through the
    # standard CLI > env > config.json > default precedence chain via
    # ``resolve_setting('lanes.<tier>.timeout_s', ...)``.
    timeout_s: float | None = None
    # lane_capability_placement_split.md Phase 3b: explicit ordered placement
    # for this tier (declarative twin of LaneConfig.placement). ``()`` (the
    # default) means "derive from the remote_* fields above" — existing configs
    # behave identically. When non-empty, it is the operator's declarative
    # placement; CLI flags (--llm/--cloud-lane) still edit it per the
    # CLI > config precedence chain. Resolved into worker_pool.ProviderPlacement
    # (api_key_ref → api_key) at lane-build time.
    placement: tuple[LaneTierPlacement, ...] = ()
    extra: dict[str, Any] = field(default_factory=dict, hash=False, compare=False)

    def __post_init__(self) -> None:
        collisions = _LANE_TIER_DECLARED_FIELDS & set(self.extra.keys())
        if collisions:
            raise ConfigurationError(
                f"LaneTierConfig: extra dict contains key(s) that collide "
                f"with declared fields: {sorted(collisions)}. extra is for "
                f"forward-growth additive metadata only — declared fields "
                f"go in their own slots."
            )
        if self.timeout_s is not None:
            if not isinstance(self.timeout_s, (int, float)):
                raise ConfigurationError(
                    f"LaneTierConfig.timeout_s must be a number, got "
                    f"{type(self.timeout_s).__name__}: {self.timeout_s!r}"
                )
            if self.timeout_s <= 0:
                raise ConfigurationError(
                    f"LaneTierConfig.timeout_s must be positive, got {self.timeout_s}. Use None for backend default."
                )


@dataclass(frozen=True)
class LanesConfigSection:
    """Per-tier remote routing config keyed by frozen tier-name set.

    SHAPE-FROZEN at 1.0 (CC3) — path (b) per config_unification.md IM1
    fold. Keyed by the lane-tier-names invariant (``large``, ``medium``,
    ``small``). Adding a new tier post-1.0 is a major-version bump.
    """

    large: LaneTierConfig = field(default_factory=LaneTierConfig)
    medium: LaneTierConfig = field(default_factory=LaneTierConfig)
    small: LaneTierConfig = field(default_factory=LaneTierConfig)


@dataclass(frozen=True)
class CloudConfigSection:
    """Cloud-LLM fallback config.

    SHAPE-FROZEN at 1.0 (CC3) — path (b). ``redaction_policy`` is a
    frozen enum; cloud-LLM contract is tightly coupled to the
    redaction layer.
    """

    enabled: bool = False
    max_lanes: int = 0
    fallback_model: str | None = None
    session_budget_usd: float = 5.0
    redaction_policy: Literal["standard", "relaxed", "strict"] = "standard"


@dataclass(frozen=True)
class MemoryConfigSection:
    """How memory decides what to keep (memory-strength plan).

    SHAPE-FROZEN at 1.0 (CC3) — path (b), like the other config sections: the shape is the schema
    contract, and a new knob is an optional field with a default.

    ``strategy`` selects the retention model. ``access_based`` is today's — recency + access count
    + out-degree — and stays the default until the plan's Phase 5 earns the flip;
    ``importance_based`` and ``composite`` are the existing salience-weighted and blended ones.
    ``strength`` -- the Bjork storage/retrieval model, ``R = exp(-dt/S)`` on the experience clock --
    landed in Phase 2c-3, TOGETHER with the strategy that implements it: accepting the name earlier
    would have taken the setting and then crashed at the first consolidation, far from the command
    that set it. An unknown name RAISES at both doors (here and in
    ``config_writer``): ``memory.strategy=strenght`` must never quietly run ``access_based``,
    which is exactly the silent fallback the plan set out to close.

    ``s_base`` and ``k`` tune that model's encoding equation, ``S0 = s_base * (1 + k * tag)``.
    ``s_base`` is in the experience clock's own MICROSECONDS -- the unit ``R = exp(-dt/S)`` compares
    against, so there is no conversion anywhere on the path to get wrong. Both default to ``None``
    meaning "whatever the model's own default is" (``memory/encoding.py``), so the defaults live in
    ONE place rather than being copied into the schema where they would drift. They ship in 2c-3
    because that is the phase whose code READS them: a config key nothing reads is the defect
    2c-1's review caught, and it is not fixed by adding the key earlier.
    """

    strategy: Literal["access_based", "importance_based", "composite", "strength"] = "access_based"
    s_base: float | None = None
    k: float | None = None
    # Retroactive tagging's window (2d-2), in experience MICROSECONDS; None = the model's default.
    retro_tau_us: int | None = None
    retro_cutoff_us: int | None = None

    def __post_init__(self) -> None:
        # config_writer only coerces str values, so a Python-API caller with a non-str (or a typo)
        # would slip past it; this is the second door.
        if self.strategy not in _VALID_MEMORY_STRATEGIES:
            raise ConfigurationError(
                f"config: memory.strategy: expected one of {sorted(_VALID_MEMORY_STRATEGIES)}, got {self.strategy!r}"
            )
        # An unusable knob is refused HERE, where the operator set it. Unvalidated it would raise
        # inside a capture instead -- and on the async capture worker, whose broad handler turns
        # that into a LOST memory and no report of the real mistake.
        if self.s_base is not None and (not math.isfinite(self.s_base) or self.s_base <= 0.0):
            raise ConfigurationError(f"config: memory.s_base: must be finite and positive, got {self.s_base!r}")
        if self.k is not None and (not math.isfinite(self.k) or self.k < 0.0):
            raise ConfigurationError(f"config: memory.k: must be finite and non-negative, got {self.k!r}")
        for name in ("retro_tau_us", "retro_cutoff_us"):
            value = getattr(self, name)
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value <= 0):
                raise ConfigurationError(f"config: memory.{name}: must be a positive int (µs), got {value!r}")


@dataclass(frozen=True)
class ProxyConfigSection:
    """Leader-proxy admission control and the remote-admin opt-in (``allow_remote_update``, 1.3).

    SHAPE-FROZEN at 1.0 (CC3) — path (b).
    """

    max_concurrent: int = 4
    rate_limit_rpm: int = 0
    # Opt-in for the leader's /v1/admin/{update,install,restart,llm-swap}
    # (2026-10-14: no longer on by default for leaders). Env override:
    # MAXIM_PROXY_ALLOW_REMOTE_UPDATE. Read per request through
    # leader_proxy._remote_update_allowed.
    allow_remote_update: bool = False


@dataclass(frozen=True)
class AutoSpawnConfigSection:
    """Auto-spawn behavior for llama-cpp-server and cloudflared.

    SHAPE-FROZEN at 1.0 (CC3) — path (b).
    """

    llm_server: bool = True
    tunnel: bool = True
    port: int = 8100
    timeout_s: int = 120


@dataclass(frozen=True)
class DataConfigSection:
    """Data paths + disk budget.

    SHAPE-FROZEN at 1.0 (CC3) — path (b).
    """

    home: str | None = None
    budget_gb: float | None = None


@dataclass(frozen=True)
class SimConfigSection:
    """Simulation-runner tuning knobs.

    SHAPE-FROZEN at 1.0 (CC3) — path (b).

    ``aut_turn_timeout_s`` is the generative runner's per-turn AUT
    response window. 30s keeps narrator pacing snappy for fast models
    (IDLE-detection: a confused/frozen infant shouldn't stall the
    narrative). Reasoning models (DeepSeek-R1 distills) emit ``<think>``
    chains taking ~150s/action, so a reasoning-model run sets this to
    e.g. 300 via ``maxim config set sim.aut_turn_timeout_s 300`` (or the
    ``MAXIM_SIM_AUT_TURN_TIMEOUT_S`` env override). Clamped to [5, 1800]
    at resolve time.

    ``substrate_explore_bonus_weight`` is the substrate exploration policy
    lever (substrate_exploration_policy.md, 1.1): a novelty bonus
    ``weight / (1 + visit_count)`` added per available tool in
    ``NAc.recommend_action`` to break substrate-primary argmax fixation. 0.0
    (default) == OFF == byte-identical legacy argmax (the Exp 41 control arm);
    Exp 41's treatment arm sets it > 0 (e.g. 0.4 via
    ``maxim config set sim.substrate_explore_bonus_weight 0.4`` or the
    ``MAXIM_SIM_SUBSTRATE_EXPLORE_BONUS_WEIGHT`` env override). Clamped to
    ``>= 0`` at resolve time. Substrate-primary only.

    ``drive_gate_enabled`` is the drive-gating (motivated-attention) opt-in
    (Exp 42): when True, ``NAc.recommend_action`` narrows exploitation-phase
    selection to drive-relevant tools while a drive exceeds its gate threshold,
    so an always-succeeding zero-stakes tool can't fixate the agent away from a
    pressing need. False (default) == legacy semantics (learned-link primacy);
    set True via ``maxim config set sim.drive_gate_enabled true`` or the
    ``MAXIM_SIM_DRIVE_GATE_ENABLED`` env override. Substrate-primary only.
    """

    aut_turn_timeout_s: float = 30.0
    substrate_explore_bonus_weight: float = 0.0
    drive_gate_enabled: bool = False
    # B4 prereq 4 (owner decision 2026-12-17): when True, the sim bridge ends an AUT turn only once the AUT loop has
    # PARKED after the turn's last action (its last LLM job consumed, nothing pending), bounded by the turn timeout,
    # instead of 3 s after the last action. A turn bounded by action, not time. Config-only, default off, so every
    # other sim keeps today's pacing; B4's pinned config.json turns it on and the B4 fence requires it.
    aut_turn_wait_for_park: bool = False


@dataclass(frozen=True)
class ConsoleConfigSection:
    """Local Console (``maxim serve``) settings.

    SHAPE-FROZEN at 1.0 (CC3) — path (b). ``port`` matches the maxim-pulse Vite
    dev-proxy default; ``ui_dist`` points at the built Console static bundle
    (unset → the packaged default / a "not installed" page).
    """

    port: int = 8765
    ui_dist: str | None = None
    # Sandbox-launch (2026-09-03) additions. They shipped under 1.0 without a
    # bump, which #856 corrected (1.1). Validated HERE
    # (`coerce_agent_id`, the int/bool/list coercers), so `maxim config set`
    # and env both refuse a bad value at write/read time rather than at the
    # first Talk request.
    # Which `agents/<id>/` home the console fronts; `None` → "console_agent".
    agent_id: str | None = None
    # Sandbox mode: close the host-acting surfaces (probe-by-url, mesh setup,
    # diagnose), gate /ws on Origin, cap run input. Read once at build_app.
    sandbox: bool = False
    # Trusted non-local origins, canonicalized loudly by the server: feeds the
    # ALWAYS-ON trust guard (Origin allowed on state-changing requests + /ws;
    # each origin's host is also an allowed request Host) and, under sandbox
    # mode, the /ws origin-REQUIRED gate. Empty = loopback-only trust.
    allowed_origins: tuple[str, ...] = ()
    # Sandbox-mode cap on RunRequest.input length.
    max_input_chars: int = 16000
    # The console's stop budget in seconds (#1438, config 1.4): what a lifespan shutdown or a `maxim serve` signal
    # may spend saving before it returns; 15 s fits pulse's ~20 s kill. `build_app(stop_budget_s=)` overrides it.
    stop_budget_s: float = 15.0


@dataclass(frozen=True)
class ToolsConfigSection:
    """Hard tool allow/deny lists for console agents (``MaximHandle``).

    SHAPE-FROZEN at 1.0 (CC3) — path (b). Additive optional section
    (1.1.3): both fields default to "unconfigured", which gives the console
    executor an empty deny list under ceiling ``ALL``
    (``runtime/tool_policy.py::policy_from_tools_settings``, #1315 item 3) —
    the behaviour of the pre-1.1.3 console, where ``AgentPermissions``
    existed but was never armed outside campaign YAML.

    ``allow`` — when set, the ONLY tools the console agent may invoke
    (``None`` = every registered tool, the default). ``deny`` — tools
    refused even when listed in ``allow`` (checked first). Entries are
    exact tool names, or ``kind:<kind>`` selectors matching every tool
    whose ``Tool.kind`` equals ``<kind>`` (e.g.
    ``kind:sem-modulator-derived`` admits every generated SEM affordance
    tool without naming each per-entity tool). Env form is
    comma-separated (``MAXIM_TOOLS_ALLOW=respond,speak,kind:sem-modulator-derived``);
    JSON form is a list of strings. Enforced at
    ``runtime/executor.py::Executor.execute`` via
    ``agents/permissions.py::AgentPermissions.can_invoke_tool``.

    Scope: the console agent (``MaximHandle``). Because a campaign adopts the
    handle's instance, an Adventure runs under the same list — a Talk-shaped
    ``allow`` refuses every campaign tool. The minimal list that keeps both
    modes working is ``respond,speak,say,think,examine,choose,memory_recall,
    kind:sem-modulator-derived`` (verify against the campaign lease with a
    smoke run). Judged on the CANONICAL tool name after alias resolution;
    a deny still applies to the alias source. An all-blank env value is
    UNSET, never "no tools" (config.json ``[]`` is the explicit form).
    """

    allow: tuple[str, ...] | None = None
    deny: tuple[str, ...] = ()


@dataclass(frozen=True)
class VoiceConfigSection:
    """The voice-turn gate's settings (#1729, config 1.6).

    SHAPE-FROZEN at 1.0 (CC3) — path (b), like the other config sections: the shape is the schema
    contract, a new field bumps ``CONFIG_FORMAT_VERSION``'s minor.

    ``max_actions_per_minute`` — how many voice-origin actions (VOICE or UNKNOWN origin, follow-ups included) one
    autonomy controller dispatches in any 60 s on a monotonic clock; the next is refused ("voice rate cap"). At
    least 1: there is no "0 = unlimited", a voice turn is always capped. Resets on restart. Sits on top of
    ``SafetyConstraints.max_actions_per_minute``.
    """

    max_actions_per_minute: int = 6


@dataclass(frozen=True)
class DoctorConfigSection:
    """``maxim doctor``'s settings (#1295, config 1.8).

    SHAPE-FROZEN at 1.0 (CC3) — path (b), like the other config sections: the shape is the schema
    contract, a new field bumps ``CONFIG_FORMAT_VERSION``'s minor.

    ``advisory_check`` — whether doctor checks the repository's published security advisories against this
    install (``doctor/advisories.py``). On by default (owner decision D2); the check contacts api.github.com, and
    this key is its off switch. Config-only: no env alias.
    """

    advisory_check: bool = True


@dataclass(frozen=True)
class MaximConfig:
    """Top-level Maxim instance config.

    SHAPE-FROZEN at 1.0 (CC3) — path (b) per config_unification.md IM1
    fold. Top-level shape is the schema contract; field additions go
    inside section types, and a NEW root section is allowed with a minor
    format bump (``voice`` in 1.6, #1729). Adding ANY field or section, in
    any section, bumps CONFIG_FORMAT_VERSION's minor -- an older build
    tolerates unknown keys only in a NEWER-minor file (#856; guarded by
    tests/unit/test_config_format_version_856.py). Removing or renaming one
    requires ``_format_version 2.0`` + a migration step in the same commit.

    A config returned by :func:`load_config` (and by the writer's
    ``mutate_config``) also carries, in memory only, the paths its file sets
    (``_explicit_paths``, read with :func:`explicit_paths`; format 1.2). It is
    NOT a field: ``dataclasses.replace()`` drops it and ``==``/``hash`` ignore
    it, so two equal configs can resolve differently — resolve through the
    loaded instance, never a ``replace()`` of it. A config built in code has
    none and is read by the pre-1.2 rule (value != default).

    Field order: ``_format_version`` is declared first per the
    underscore-sort-first convention (N1 fold from the review round —
    matches ``maxim.utils.format_version`` precedent so the field
    appears before payload keys in ``json.dumps(..., sort_keys=True)``
    output).
    """

    _format_version: str = CONFIG_FORMAT_VERSION
    role: Literal["leader", "peer", "solo"] | None = None
    llm: LLMConfigSection = field(default_factory=LLMConfigSection)
    lanes: LanesConfigSection = field(default_factory=LanesConfigSection)
    cloud: CloudConfigSection = field(default_factory=CloudConfigSection)
    proxy: ProxyConfigSection = field(default_factory=ProxyConfigSection)
    auto_spawn: AutoSpawnConfigSection = field(default_factory=AutoSpawnConfigSection)
    data: DataConfigSection = field(default_factory=DataConfigSection)
    sim: SimConfigSection = field(default_factory=SimConfigSection)
    console: ConsoleConfigSection = field(default_factory=ConsoleConfigSection)
    tools: ToolsConfigSection = field(default_factory=ToolsConfigSection)
    memory: MemoryConfigSection = field(default_factory=MemoryConfigSection)
    voice: VoiceConfigSection = field(default_factory=VoiceConfigSection)
    doctor: DoctorConfigSection = field(default_factory=DoctorConfigSection)


# ─────────────────────────────────────────────────────────────────────────────
# Absorbed env-var registry + field-path mapping
# ─────────────────────────────────────────────────────────────────────────────


_FIELD_TO_ENV: dict[str, str] = {
    "role": "MAXIM_ROLE",
    "console.port": "MAXIM_CONSOLE_PORT",
    "console.ui_dist": "MAXIM_CONSOLE_UI_DIST",
    "console.agent_id": "MAXIM_CONSOLE_AGENT_ID",
    "console.sandbox": "MAXIM_CONSOLE_SANDBOX",
    "console.allowed_origins": "MAXIM_CONSOLE_ALLOWED_ORIGINS",
    "console.max_input_chars": "MAXIM_CONSOLE_MAX_INPUT_CHARS",
    "console.stop_budget_s": "MAXIM_CONSOLE_STOP_BUDGET_S",
    "llm.enabled": "MAXIM_LLM_ENABLED",
    "llm.profile": "MAXIM_LLM_PROFILE",
    "llm.n_ctx": "MAXIM_LLM_N_CTX",
    "llm.backend": "MAXIM_LLM_BACKEND",
    "llm.auto_download": "MAXIM_AUTO_DOWNLOAD_MODELS",
    "llm.max_response_tokens": "MAXIM_LLM_MAX_RESPONSE_TOKENS",
    "llm.deliberation_max_cycles": "MAXIM_LLM_DELIBERATION_MAX_CYCLES",
    "lanes.large.remote_url": "MAXIM_LANE_LARGE_REMOTE_URL",
    "lanes.large.remote_model": "MAXIM_LANE_LARGE_REMOTE_MODEL",
    "lanes.large.remote_api_key_ref": "MAXIM_LANE_LARGE_REMOTE_API_KEY",
    "lanes.large.timeout_s": "MAXIM_LANE_LARGE_TIMEOUT_S",
    "lanes.medium.remote_url": "MAXIM_LANE_MEDIUM_REMOTE_URL",
    "lanes.medium.remote_model": "MAXIM_LANE_MEDIUM_REMOTE_MODEL",
    "lanes.medium.remote_api_key_ref": "MAXIM_LANE_MEDIUM_REMOTE_API_KEY",
    "lanes.medium.timeout_s": "MAXIM_LANE_MEDIUM_TIMEOUT_S",
    "lanes.small.remote_url": "MAXIM_LANE_SMALL_REMOTE_URL",
    "lanes.small.remote_model": "MAXIM_LANE_SMALL_REMOTE_MODEL",
    "lanes.small.remote_api_key_ref": "MAXIM_LANE_SMALL_REMOTE_API_KEY",
    "lanes.small.timeout_s": "MAXIM_LANE_SMALL_TIMEOUT_S",
    "cloud.enabled": "MAXIM_LLM_CLOUD_ENABLED",
    "cloud.max_lanes": "MAXIM_MAX_CLOUD_LANES",
    "cloud.fallback_model": "MAXIM_CLOUD_FALLBACK_MODEL",
    "cloud.session_budget_usd": "MAXIM_CLOUD_SESSION_BUDGET",
    "cloud.redaction_policy": "MAXIM_LLM_REDACTION_POLICY",
    "memory.strategy": "MAXIM_MEMORY_STRATEGY",
    "memory.s_base": "MAXIM_MEMORY_S_BASE",
    "memory.k": "MAXIM_MEMORY_K",
    "memory.retro_tau_us": "MAXIM_MEMORY_RETRO_TAU_US",
    "memory.retro_cutoff_us": "MAXIM_MEMORY_RETRO_CUTOFF_US",
    "proxy.max_concurrent": "MAXIM_PROXY_MAX_CONCURRENT",
    "proxy.rate_limit_rpm": "MAXIM_PROXY_RATE_LIMIT_RPM",
    "proxy.allow_remote_update": "MAXIM_PROXY_ALLOW_REMOTE_UPDATE",
    "auto_spawn.llm_server": "MAXIM_AUTO_SPAWN_LLM_SERVER",
    "auto_spawn.tunnel": "MAXIM_AUTO_SPAWN_TUNNEL",
    "auto_spawn.port": "MAXIM_AUTO_SPAWN_PORT",
    "auto_spawn.timeout_s": "MAXIM_AUTO_SPAWN_TIMEOUT_S",
    "data.home": "MAXIM_DATA_HOME",
    "data.budget_gb": "MAXIM_DATA_BUDGET_GB",
    "sim.aut_turn_timeout_s": "MAXIM_SIM_AUT_TURN_TIMEOUT_S",
    "sim.substrate_explore_bonus_weight": "MAXIM_SIM_SUBSTRATE_EXPLORE_BONUS_WEIGHT",
    "sim.drive_gate_enabled": "MAXIM_SIM_DRIVE_GATE_ENABLED",
    "tools.allow": "MAXIM_TOOLS_ALLOW",
    "tools.deny": "MAXIM_TOOLS_DENY",
    "voice.max_actions_per_minute": "MAXIM_VOICE_MAX_ACTIONS_PER_MINUTE",
}

_CONFIG_ONLY_FIELDS: frozenset[str] = frozenset({"llm.offline", "sim.aut_turn_wait_for_park", "doctor.advisory_check"})
"""Scalar fields settable only in config.json, with no env alias: ``llm.offline`` (#1315 item 10a), whose env
counterpart is the latch's own ``MAXIM_OFFLINE``; ``sim.aut_turn_wait_for_park`` (B4 prereq 4), which a run must take
from its pinned config, never a stray env var; ``doctor.advisory_check`` (#1295), the advisory check's off switch
(no new env var, by the note's privacy section)."""

SETTABLE_FIELDS: frozenset[str] = frozenset(_FIELD_TO_ENV) | _CONFIG_ONLY_FIELDS
"""Every scalar field path ``maxim config get/set/unset/list`` and :func:`resolve_setting` accept."""


_ABSORBED_ENV_VARS: frozenset[str] = frozenset(_FIELD_TO_ENV.values())
"""Module-level frozenset of every env var the schema absorbs. Used by
the once-per-startup deprecation INFO log (I-4 fold) — when a
``resolve_setting`` call hits an env-var present in this set, the
loader logs an INFO suggesting migration to ``config.json`` exactly
once across the process lifetime."""


_warned_envs: set[str] = set()
"""Module-level set of env-var names we have already emitted the
deprecation INFO for in this process. Cleared by
:func:`_reset_warned_envs` (test-only helper). Production code must
NOT clear this — the "fire once per startup" semantics are load-bearing
to keep the log from spamming per-lane-resolution dispatch."""


# ─────────────────────────────────────────────────────────────────────────────
# Path resolution
# ─────────────────────────────────────────────────────────────────────────────


def config_path() -> Path:
    """Return the platform-appropriate ``config.json`` path.

    Resolved through :func:`maxim.utils.paths.maxim_config_dir`, the one
    resolver, so all four declarative config files (``peer.yml``,
    ``mesh.yml``, ``profiles.yml``, ``config.json``) live in the same directory.
    """
    return maxim_config_dir() / "config.json"


def engage_offline_if_configured() -> bool:
    """Engage ``maxim._offline`` when config.json sets ``llm.offline: true`` (#1315 item 10, §6 "Startup order").

    ``cli.py::main``, ``build_primary_router`` and every ``api`` build call this first, before any subprocess or
    socket, so it reads only the file (:func:`_read_config_json`, the read :func:`load_config` makes): no spawn, no
    socket, no validation. A file that would fail validation still engages on the raw key (fail-closed). A missing
    or empty file engages nothing. A file that cannot be read or parsed raises :class:`ConfigurationError`, because
    whether it means offline is unknowable (owner decision V20, 2026-11-03). Returns whether the latch is up."""
    from maxim import _offline

    data = _read_config_json(config_path())  # a root that is not an object raises there (V20)
    llm = data.get("llm") if data is not None else None
    if isinstance(llm, dict) and llm.get("offline") is True:
        _offline.engage("llm.offline")
    return _offline.is_offline()


# ─────────────────────────────────────────────────────────────────────────────
# Env-var presence test (C-1 fold)
# ─────────────────────────────────────────────────────────────────────────────


def _env_is_set(name: str) -> bool:
    """Return True iff env var is set to a non-empty, non-whitespace value.

    Fold C-1: POSIX shells can ``export FOO=`` (empty string) and
    the result is still "present" to :func:`os.environ.get`. The
    2026-06-01 Mac Mini trigger was exactly a leaked-then-emptied env
    var silently shadowing ``config.json``. Empty-after-strip is
    treated as unset.
    """
    raw = os.environ.get(name)
    return raw is not None and raw.strip() != ""


# ─────────────────────────────────────────────────────────────────────────────
# Coercion table (C-2 fold)
# ─────────────────────────────────────────────────────────────────────────────


def _coerce_bool(raw: str, field_path: str) -> bool:
    """Parse a string env value into bool per the C-2 coercion table.

    Truthy: ``{"1", "true", "yes", "on"}`` (case-insensitive, post-strip).
    Falsy: ``{"0", "false", "no", "off"}``. Anything else raises
    :class:`ConfigurationError`. Empty string is rejected upstream by
    :func:`_env_is_set`.
    """
    normalized = raw.strip().lower()
    if normalized in _TRUTHY:
        return True
    if normalized in _FALSY:
        return False
    raise ConfigurationError(
        f"config: {field_path}: expected bool-like value (one of {sorted(_TRUTHY | _FALSY)}), got {raw!r}"
    )


def _coerce_int(raw: str, field_path: str, *, min_val: int | None = None, max_val: int | None = None) -> int:
    """Parse a string env value into int + range-validate per C-2."""
    try:
        value = int(raw.strip())
    except ValueError as e:
        raise ConfigurationError(f"config: {field_path}: expected int, got {raw!r}") from e
    if min_val is not None and value < min_val:
        raise ConfigurationError(f"config: {field_path}: value {value} below minimum {min_val}")
    if max_val is not None and value > max_val:
        raise ConfigurationError(f"config: {field_path}: value {value} above maximum {max_val}")
    return value


def _coerce_float(raw: str, field_path: str, *, min_val: float | None = None) -> float:
    """Parse a string env value into float + lower-bound check per C-2."""
    try:
        value = float(raw.strip())
    except ValueError as e:
        raise ConfigurationError(f"config: {field_path}: expected float, got {raw!r}") from e
    if min_val is not None and value < min_val:
        raise ConfigurationError(f"config: {field_path}: value {value} below minimum {min_val}")
    return value


def _coerce_enum(raw: str, field_path: str, valid: frozenset[str]) -> str:
    """Match a string env value against an enum set (case-insensitive, post-strip)."""
    normalized = raw.strip().lower()
    if normalized not in valid:
        raise ConfigurationError(f"config: {field_path}: expected one of {sorted(valid)}, got {raw!r}")
    return normalized


def _coerce_role(raw: str, field_path: str) -> str:
    """Coerce a role value. Auto-converts the legacy ``client`` name to ``peer``.

    The legacy term comes from ``runtime/leader_mode.py::RoleName`` which
    used ``client`` for what ``runtime/role.py`` calls ``peer``. The
    C3 unification (see config_unification.md) collapses both onto the
    ``role.py`` vocabulary; this coercion runs at load time to keep
    existing operator setups working.
    """
    normalized = raw.strip().lower()
    if normalized == "client":
        logger.warning(
            "config: %s='client' is the legacy leader_mode.py term; "
            "coerced to 'peer'. Update your config / env var to 'peer'.",
            field_path,
        )
        return "peer"
    if normalized in _VALID_ROLES:
        return normalized
    raise ConfigurationError(f"config: {field_path}: expected one of {sorted(_VALID_ROLES)}, got {raw!r}")


def _validate_api_key_ref(value: str, field_path: str) -> str:
    """Validate an api_key_ref value at load time per cross-confirmed I-3 + IM3 fold.

    Two modes ONLY: file path (starts with ``/`` or ``~``) or keyring
    URI (matches ``keyring:<service>:<account>``). Any other string is
    rejected with a fix-hint — the original draft's "inline plain
    string with deprecation WARNING" mode was identified by both
    review lenses as a footgun that lets ``maxim config set ... sk-abc``
    cheerfully write mode-0644 plaintext keys to disk.

    Empty string and ``None`` are both treated as unset (no ref).
    """
    if not value:
        return value
    if value.startswith("/") or value.startswith("~"):
        return value
    if value.startswith("keyring:"):
        if value.count(":") < 2:
            raise ConfigurationError(
                # Never echo the value: a key pasted after `keyring:` is key material.
                f"config: {field_path}: keyring URI must be 'keyring:<service>:<account>' (the value is not shown)"
            )
        return value
    raise ConfigurationError(
        f"config: {field_path}: must be a file path (starting with '/' or '~') "
        f"or a keyring URI ('keyring:<service>:<account>'). "
        # Never echo the value: it is key material, and this message reaches doctor's rows, which ``GET /api/diagnose``
        # hands to every caller, and any log of the error.
        f"Inline plaintext API keys are NOT supported — got an inline value (not shown). "
        f"Fix: write the key to a mode-0600 file (e.g., ~/.config/maxim/api_key) "
        f"and reference it by path."
    )


# Field paths whose value is a ``tuple[str, ...]`` — comma-separated in the
# env form, a JSON list in ``config.json``.
_LIST_FIELDS: frozenset[str] = frozenset({"tools.allow", "tools.deny", "console.allowed_origins"})

# The throwaway sim AUT's id — reserved everywhere a persistent agent id is
# accepted (console handle, `console.agent_id`), because attribution keyed on
# it would silently merge a persistent agent with the sim's throwaway state.
SIM_AUT_AGENT_ID = "sim_aut"
_AGENT_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")


def coerce_agent_id(raw: str, field_path: str) -> str:
    """Validate an `agents/<id>/` home name: one path segment, not reserved."""
    value = raw.strip()
    if value == SIM_AUT_AGENT_ID:
        raise ConfigurationError(f"config: {field_path}: {SIM_AUT_AGENT_ID!r} is reserved for the throwaway sim AUT")
    if not _AGENT_ID_PATTERN.fullmatch(value):
        raise ConfigurationError(
            f"config: {field_path}: {value!r} must be a single path segment of [A-Za-z0-9_-] "
            "(it names a directory under agents/)"
        )
    return value


def _env_is_blank_list(env_name: str, field_path: str) -> bool:
    """An all-blank list env value (``" , "``) is UNSET for precedence too.

    ``_coerce_for_field`` already maps it to ``None`` for ``tools.allow``;
    without this, ``resolve_setting`` would still take the env branch and
    return ``(None, "env")``, SHADOWING a config.json allow-list with "no
    gate" — fail-open from a stray comma (second-round review finding).
    Only list fields can coerce to ``None``, so the guard is that narrow.
    """
    return field_path in _LIST_FIELDS and _coerce_for_field(os.environ[env_name], field_path) is None


def _coerce_name_list(raw: str, field_path: str) -> tuple[str, ...]:
    """Split a comma-separated env value into an ordered, de-duplicated tuple."""
    names = [part.strip() for part in raw.split(",")]
    return tuple(dict.fromkeys(name for name in names if name))


def _coerce_for_field(raw: str, field_path: str) -> Any:
    """Dispatch coercion based on field path. Returns the typed value.

    Note: ``remote_api_key_ref`` env values are NOT validated against
    the path/keyring schema here. The cross-confirmed I-3/IM3 fold
    (inline-string rejected) applies to ``config.json`` writes and
    parse-time validation only — the legacy ``MAXIM_LANE_<TIER>_
    REMOTE_API_KEY`` env var legitimately holds an inline key value
    (that's its pre-C4 semantics). :func:`resolve_api_key_ref` handles
    all three forms (path, keyring URI, inline) for downstream
    consumers.
    """
    # Booleans
    if field_path in {
        "llm.enabled",
        "llm.auto_download",
        "llm.offline",
        "cloud.enabled",
        "auto_spawn.llm_server",
        "auto_spawn.tunnel",
        "proxy.allow_remote_update",
        "sim.drive_gate_enabled",
        "sim.aut_turn_wait_for_park",
        "console.sandbox",
        "doctor.advisory_check",
    }:
        return _coerce_bool(raw, field_path)
    # Integer fields with range constraints
    if field_path == "console.max_input_chars":
        return _coerce_int(raw, field_path, min_val=1)
    if field_path == "console.agent_id":
        return coerce_agent_id(raw, field_path)
    if field_path == "llm.n_ctx":
        return _coerce_int(raw, field_path, min_val=256)
    if field_path in {"llm.max_response_tokens", "llm.deliberation_max_cycles", "voice.max_actions_per_minute"}:
        return _coerce_int(raw, field_path, min_val=1)
    if field_path in {"cloud.max_lanes", "proxy.max_concurrent", "proxy.rate_limit_rpm"}:
        return _coerce_int(raw, field_path, min_val=0)
    if field_path == "auto_spawn.port":
        return _coerce_int(raw, field_path, min_val=1, max_val=65535)
    if field_path == "auto_spawn.timeout_s":
        return _coerce_int(raw, field_path, min_val=1)
    # Float fields
    if field_path == "cloud.session_budget_usd":
        return _coerce_float(raw, field_path, min_val=0.0)
    if field_path == "console.stop_budget_s":
        value = _coerce_float(raw, field_path, min_val=0.0)
        return _range_check_float(value, field_path)
    if field_path == "data.budget_gb":
        return _coerce_float(raw, field_path, min_val=0.0)
    if field_path == "memory.s_base":
        # Strictly positive and FINITE: S = 0 divides by zero in R = exp(-dt/S) at the first score,
        # and a NaN poisons every comparison it touches while passing any ``< 0`` range check
        # (``nan < 0`` is False -- which is exactly how it got through the first version of this
        # branch). RAISES rather than clamping: a base strength is a modelling decision, not a
        # lever magnitude, and silently rounding one up would be a measurement nobody made.
        value = _coerce_float(raw, field_path, min_val=0.0)
        if not math.isfinite(value) or value <= 0.0:
            raise ConfigurationError(f"config: {field_path}: must be finite and positive, got {value}")
        return value
    if field_path in ("memory.retro_tau_us", "memory.retro_cutoff_us"):
        return _coerce_int(raw, field_path, min_val=1)
    if field_path == "memory.k":
        value = _coerce_float(raw, field_path, min_val=0.0)
        if not math.isfinite(value):
            raise ConfigurationError(f"config: {field_path}: must be finite, got {value}")
        return value
    if field_path == "sim.aut_turn_timeout_s":
        # Tuning knob (narrator pacing vs reasoning-model thinking time):
        # CLAMP out-of-range to [5, 1800] rather than raise. A too-large
        # value just waits longer; a sub-5s window would starve any model.
        # Malformed (non-numeric) still raises via _coerce_float — the
        # sim-side reader falls back to the 30s default on that.
        value = _coerce_float(raw, field_path)
        return max(AUT_TURN_TIMEOUT_MIN_S, min(value, AUT_TURN_TIMEOUT_MAX_S))
    if field_path == "sim.substrate_explore_bonus_weight":
        # Exploration novelty-bonus weight (substrate_exploration_policy.md).
        # CLAMP to >= 0 rather than raise: a negative weight is meaningless
        # (it would penalise novel tools), 0 == off, any positive value is a
        # valid lever magnitude. Malformed (non-numeric) still raises via
        # _coerce_float; the bio_stack reader falls back to the 0.0 default.
        value = _coerce_float(raw, field_path)
        return max(0.0, value)
    if field_path.startswith("lanes.") and field_path.endswith(".timeout_s"):
        # llm_timeout_scalability.md Stage 2: strictly positive (matches
        # LaneTierConfig.__post_init__ validation). Zero or negative
        # would mean "give up immediately," which is never useful and
        # would brick the lane.
        value = _coerce_float(raw, field_path, min_val=0.0)
        if value <= 0.0:
            raise ConfigurationError(f"config: {field_path}: must be positive, got {value}")
        return value
    # Enum fields
    if field_path == "role":
        return _coerce_role(raw, field_path)
    if field_path == "llm.backend":
        return _coerce_enum(raw, field_path, _VALID_BACKENDS)
    if field_path == "cloud.redaction_policy":
        return _coerce_enum(raw, field_path, _VALID_REDACTION_POLICIES)
    if field_path == "memory.strategy":
        return _coerce_enum(raw, field_path, _VALID_MEMORY_STRATEGIES)
    # Comma-separated name lists. Order kept, duplicates dropped, blanks
    # skipped. An all-blank ``tools.allow`` (``"  ,  "``) collapses to UNSET
    # (None) here, explicitly: ``_env_is_set`` only strips whitespace, so
    # without this branch a stray comma would arm a deny-everything gate the
    # agent could never reply through. config.json ``"allow": []`` stays the
    # one way to say "no tools". ``tools.deny`` / ``console.allowed_origins``
    # keep the empty tuple (empty deny = nothing denied; empty origins =
    # loopback-only trust guard, and is refused by the server under sandbox
    # mode, which needs at least one listed origin).
    if field_path in _LIST_FIELDS:
        names = _coerce_name_list(raw, field_path)
        if field_path == "tools.allow" and not names:
            return None
        return names
    # API key refs from env: pass through as-is (legacy semantics —
    # MAXIM_LANE_*_REMOTE_API_KEY holds the inline key directly).
    # config.json validation happens in _parse_lane_tier; CLI set_field
    # validation happens in _apply_field_to_section.
    if field_path.endswith(".remote_api_key_ref"):
        return raw.strip()
    # Plain strings (no transformation beyond strip for tidy values)
    return raw.strip()


# ─────────────────────────────────────────────────────────────────────────────
# Dataclass walking helpers
# ─────────────────────────────────────────────────────────────────────────────


def _walk_dot_path(obj: Any, dot_path: str) -> Any:
    """Walk a dataclass via dot-separated field names. Returns the leaf value."""
    parts = dot_path.split(".")
    for part in parts:
        obj = getattr(obj, part)
    return obj


def _read_from_config(config: MaximConfig | None, field_path: str) -> Any | None:
    """The field's value when ``config.json`` sets it, else ``None`` (so the chain falls to the default).

    A config loaded from a file carries the file's explicit paths (:func:`explicit_paths_of`): the value
    counts iff its path is one of them, even when it equals the schema default (``maxim config set
    llm.n_ctx 8192`` is the operator's choice). A config built in code (``MaximConfig()``, ``replace``)
    carries none and is read by the pre-1.2 rule: a value equal to the default is not set.
    """
    if config is None:
        return None
    try:
        actual = _walk_dot_path(config, field_path)
    except AttributeError:
        return None
    explicit = explicit_paths(config)
    if explicit is not None:
        return actual if field_path in explicit and actual is not None else None
    default = _walk_dot_path(MaximConfig(), field_path)
    if actual == default:
        return None
    return actual


_EXPLICIT_ATTR = "_explicit_paths"


def explicit_paths(config: MaximConfig) -> frozenset[str] | None:
    """The paths the file this config was loaded from sets, or None for a config built in code."""
    return getattr(config, _EXPLICIT_ATTR, None)


def _with_explicit(config: MaximConfig, paths: frozenset[str]) -> MaximConfig:
    """Attach the explicit set to a loaded config (in memory only: not a dataclass field, so invisible to
    ``fields``/``asdict``/``==``/``hash``/``replace`` — MaximConfig's shape is frozen, CC3)."""
    object.__setattr__(config, _EXPLICIT_ATTR, frozenset(paths))
    return config


def non_default_paths(config: MaximConfig) -> frozenset[str]:
    """The leaf paths whose value differs from the schema default: the pre-1.2 reading of a full dump, and
    the explicit set of a config built in code whose every non-default value is meant."""
    default = MaximConfig()
    return frozenset(p for p in config_field_paths() if _walk_dot_path(config, p) != _walk_dot_path(default, p))


def _version_tuple(value: Any) -> tuple[int, int] | None:
    if not isinstance(value, str):
        return None
    try:
        major, minor = (int(x) for x in value.split(".")[:2])
    except ValueError:
        return None
    return major, minor


def explicit_paths_of(raw: dict[str, Any] | None, config: MaximConfig) -> frozenset[str]:
    """The paths a config file sets, read by its RAW ``_format_version``.

    * none (a hand-written file: the writer has always stamped one) or ``>= 1.2``: the known leaf fields
      PRESENT with a non-null value — a lane tier's undeclared keys count as its ``extra``;
    * stamped below 1.2: a full dump whose intent is unknowable, read as today — the leaves whose value
      differs from the schema default.
    """
    if not raw:
        return frozenset()
    version = raw.get("_format_version")
    parsed = _version_tuple(version)
    if version is not None and (parsed is None or parsed < SPARSE_FORMAT_SINCE):
        return non_default_paths(config)
    present: set[str] = set()
    tier_fields = {f.name for f in fields(LaneTierConfig)}
    for path in config_field_paths():
        parts = path.split(".")
        if parts[0] == "lanes" and len(parts) == 3 and parts[2] == "extra":
            tier = (raw.get("lanes") or {}).get(parts[1]) if isinstance(raw.get("lanes"), dict) else None
            if isinstance(tier, dict) and any(k not in tier_fields for k in tier):
                present.add(path)
            continue
        node: Any = raw
        for part in parts:
            node = node.get(part) if isinstance(node, dict) else None
        if node is not None:
            present.add(path)
    return frozenset(present)


def _builtin_default(field_path: str) -> Any:
    """Return the schema default for a field via dot path."""
    return _walk_dot_path(MaximConfig(), field_path)


# ─────────────────────────────────────────────────────────────────────────────
# Precedence chain (CR3 + C-1 + I-4 folds)
# ─────────────────────────────────────────────────────────────────────────────


def resolve_memory_strategy(config: MaximConfig | None = None) -> str:
    """The ONE place a retention model is resolved: ``memory.strategy`` through the normal chain.

    Every store's config is built from this (``bio_stack``, ``agent_factory``, ``create``), so a
    run cannot end up with one memory system on a different model from another because a builder
    forgot to thread it. ``memory/`` may not import ``runtime/`` (LAYER_RULES), so the value is
    passed INTO ``HippocampusConfig`` / ``ATLConfig``; the stores never resolve it themselves.

    The ATL takes only this. A Hippocampus takes the strength knobs too, so its builders call
    :func:`resolve_hippocampus_memory_kwargs` instead -- see that function for why.
    """
    value, _source = resolve_setting("memory.strategy", config=config)
    return str(value)


def resolve_voice_max_actions_per_minute(config: MaximConfig | None = None) -> int:
    """The voice-turn gate's rate cap, ``voice.max_actions_per_minute``, through the normal chain (#1729).

    ``agents/`` may not import ``runtime/`` (LAYER_RULES), so the value is passed INTO each ``AutonomyController``
    (``voice_max_actions_per_minute=``) by the builder that constructs it, as :func:`resolve_memory_strategy`'s value
    is passed into the stores."""
    value, _source = resolve_setting("voice.max_actions_per_minute", config=config)
    return int(value)


def resolve_hippocampus_memory_kwargs(config: MaximConfig | None = None) -> dict[str, Any]:
    """Every ``memory.*`` setting a ``HippocampusConfig`` takes, as ONE splat (2c-3).

    Deliberately a bundle rather than three resolvers: with one call per setting, a builder that
    threaded the strategy and forgot the knobs would silently run the strength model on default
    tuning while the operator's ``memory.s_base`` sat in ``config.json`` doing nothing -- the
    shared-builder silent no-op, in the shape the plan has already been bitten by twice.

    An UNSET knob is omitted, not passed as ``None``: the model's own default
    (``memory/encoding.py``) then stays the single source of truth for what "unset" means, and no
    number is copied into the config schema where it could drift out of step with the equation.
    """
    kwargs: dict[str, Any] = {"memory_strategy": resolve_memory_strategy(config=config)}
    for field_path, kwarg in (("memory.s_base", "strength_s_base"), ("memory.k", "strength_k")):
        value, _source = resolve_setting(field_path, config=config)
        if value is not None:
            kwargs[kwarg] = float(value)
    for field_path, kwarg in (("memory.retro_tau_us", "retro_tau_us"), ("memory.retro_cutoff_us", "retro_cutoff_us")):
        value, _source = resolve_setting(field_path, config=config)
        if value is not None:
            kwargs[kwarg] = int(value)
    return kwargs


# A resolved value that IS a credential must never be rendered verbatim — not in a log line (the robot's journal is
# persistent and its daemon serves it on the LAN), not in a doctor row (``GET /api/diagnose`` hands those to every
# caller). The one rule for both; ``doctor/checks.py`` imports it. Same marker as
# ``runtime/decision_log.py::_capture_env_snapshot``.
SECRET_REDACTED = "<redacted>"
# "key" also covers `*_api_key`; no settable field today ends in one of the newer three, so they only protect the next.
_SECRET_FIELD_SUFFIXES: tuple[str, ...] = (
    "api_key",
    "api_key_ref",
    "key",
    "token",
    "secret",
    "password",
    "credential",
)


def is_secret_field(field_path: str) -> bool:
    """True when the LAST segment of a dotted field path names a credential.

    A predicate, not a list, so a future ``x.y.token`` or ``x.secret`` field inherits redaction without anyone
    remembering to list it.
    """
    leaf = field_path.rsplit(".", 1)[-1]
    return any(leaf == suffix or leaf.endswith("_" + suffix) for suffix in _SECRET_FIELD_SUFFIXES)


def is_secret_reference(value: object) -> bool:
    """True when a secret-field value is a REFERENCE — a file path or a ``keyring:<service>:<account>`` URI — rather
    than the credential itself.

    Narrower than :func:`_validate_api_key_ref` on purpose: that decides what may be STORED (any ``/``/``~`` path,
    any two-colon keyring URI); this decides what may be PRINTED, so a path counts only when its file exists and a
    keyring URI only when it is exactly ``keyring:<service>:<account>`` with each part a short name and neither
    key-shaped (#1912). References are safe to print; anything else in a secret field is inline key material (the loader deliberately lets
    ``MAXIM_LANE_<TIER>_REMOTE_API_KEY`` hold one — see :func:`_coerce_for_field`, and ``peer/config.py`` exports
    ``peer.yml``'s key into it).
    """
    if not isinstance(value, str):
        return False
    if value.startswith(("/", "~")):
        # Only a file that EXISTS is a printable path (#1912 A): a key pasted where a path belongs also starts with
        # `/` or `~`, and a missing "file" is exactly what it then looks like. os.path never raises here.
        return os.path.isfile(os.path.expanduser(value))
    if value.startswith("keyring:"):
        # `keyring:<service>:<account>` (#1912 B): a key pasted into either slot still has two colons. Split on EVERY
        # colon, unlike resolve_api_key_ref's split(":", 2): a third colon fails closed here.
        # An allow-list, like the path half: exactly two parts, each a conservative name (#1912 executor review: a
        # deny-list alone printed keys with a space, a `~` or extra colons in them)
        parts = value.split(":")
        return (
            len(parts) == 3
            and all(_KEYRING_PART.fullmatch(p) for p in parts[1:])
            and not any(_looks_key_shaped(p) for p in parts[1:])
        )
    return False


_KEYRING_PART = re.compile(r"[A-Za-z0-9._@-]{1,64}")


# A run of 16+ token characters. A URI has exactly two parts, so any key of 32+ characters (every provider key)
# leaves a key-shaped part even when split across the two by a colon. Fail-closed by design: a long keyring service
# or account name (a UUID, a long hostname) is redacted too, which costs only its display. The residual: a key
# shorter than 16 characters per part inside a well-formed URI still prints.
_KEY_SHAPED_SEGMENT = re.compile(r"[A-Za-z0-9_\-+/=.]{16,}")


def _looks_key_shaped(segment: str) -> bool:
    return _KEY_SHAPED_SEGMENT.fullmatch(segment) is not None


# Env values a component DERIVED from config.json and wrote back: ``lane_backends`` projects
# ``lanes.<tier>.remote_api_key_ref``'s resolved key into ``MAXIM_LANE_<TIER>_REMOTE_API_KEY`` for its backends.
# :func:`resolve_setting` skips such a value while it is still the one written: it is config.json's own setting, so
# it must not read as ``source=env``, shadow the ref it came from, or be reported as a legacy inline key. The mark is
# PROCESS-LOCAL: a child process inherits the env value but not the mark, so there it reads as an inline env key
# (still redacted). ``lane_backends._project_env(derived=True)`` is the one writer today. An operator who exports the
# SAME value while the mark is live is read as the derived copy (same key, reported as the ref): benign.
_derived_env: dict[str, str] = {}
_derived_env_lock = threading.Lock()


def mark_env_derived(name: str, value: str) -> None:
    """Record that ``name`` now holds ``value`` because it was derived from config.json (not an operator export)."""
    with _derived_env_lock:
        _derived_env[name] = value


def forget_derived_env(name: str) -> None:
    """Drop ``name``'s derived mark: its writer undid the write."""
    with _derived_env_lock:
        _derived_env.pop(name, None)


def _env_is_derived(name: str) -> bool:
    with _derived_env_lock:
        return name in _derived_env and os.environ.get(name) == _derived_env[name]


def printable_setting(field_path: str, value: object) -> object:
    """``value`` as it may be printed: unchanged unless ``field_path`` is a secret field holding inline key material,
    which becomes :data:`SECRET_REDACTED`. Unset and empty values, and references, print as themselves."""
    if not is_secret_field(field_path) or value is None or value == "" or is_secret_reference(value):
        return value
    return SECRET_REDACTED


def resolve_setting(
    field_path: str,
    cli_value: Any | None = None,
    *,
    config: MaximConfig | None = None,
) -> tuple[Any, str]:
    """Resolve a config field via the four-layer precedence chain.

    Returns ``(effective_value, source)`` where source is one of
    ``"cli" | "env" | "config" | "default"``.

    Precedence: CLI > env > config.json > builtin default.

    Logging:

    - **Convergence** (env set AND config sets same value): INFO log
      noting that ``config.json`` is ignored until env var is unset
      (CR3 fold).
    - **Divergence** (env set AND config sets different value): WARNING
      log naming both values (CR3 fold).

    Both name a value through :func:`printable_setting`, so inline key material in a secret field logs as
    ``<redacted>`` (the raw key reached the robot's journal on every ``/api/diagnose``).
    - **Deprecation** (env set for an absorbed var): INFO log
      suggesting migration, fired exactly once per env var per startup
      via the module-level :data:`_warned_envs` set (I-4 fold).
    """
    if field_path not in SETTABLE_FIELDS:
        raise ConfigurationError(f"config: unknown field path {field_path!r}. Valid paths: {sorted(SETTABLE_FIELDS)}")

    if cli_value is not None:
        return cli_value, "cli"

    # 2026-06-04 fold: when callers don't pass an explicit ``config``,
    # auto-load via the cached :func:`get_config`. Pre-fold, ``_read_from_config(None, ...)``
    # silently returned ``None``, which made every ``resolve_setting(field_path)``
    # call (no kwarg) read as "config layer is empty" and fall through to the
    # schema default — even when ``config.json`` had a real operator value.
    # Symptom: ``maxim doctor`` showed contradictory rows like "llm.n_ctx:
    # using default (8192)" alongside "llm.n_ctx: 13312 [source=config.json]"
    # because some doctor helpers passed ``config=cfg`` and others didn't.
    # Now both paths converge on the same cached config.
    if config is None:
        # A config.json that cannot be read, parsed or validated raises here, typed (ConfigDirUnreadable,
        # ConfigJsonInvalid, ConfigJsonTooNew, ConfigurationError): falling through to the defaults ran on settings
        # the operator never chose (#1403, D1). A read under the config lock raises ConfigLockHeld, a code defect.
        config = get_config()
    env_name = _FIELD_TO_ENV.get(field_path)  # None: a config-only field has no env layer
    config_value = _read_from_config(config, field_path)

    if (
        env_name is not None
        and _env_is_set(env_name)
        and not _env_is_blank_list(env_name, field_path)
        and not _env_is_derived(env_name)
    ):
        env_raw = os.environ[env_name]
        env_value = _coerce_for_field(env_raw, field_path)

        # CR3 fold: log on every layer interaction, not just mismatch.
        if config_value is not None:
            if config_value == env_value:
                logger.info(
                    "config: %s has source=env AND config.json sets the same "
                    "value (%r). config.json is ignored until env var is unset.",
                    field_path,
                    printable_setting(field_path, env_value),
                )
            else:
                logger.warning(
                    "config override: %s=%r (env) shadows %r (config.json)",
                    field_path,
                    printable_setting(field_path, env_value),
                    printable_setting(field_path, config_value),
                )

        # I-4 fold: once-per-startup deprecation INFO.
        if env_name in _ABSORBED_ENV_VARS and env_name not in _warned_envs:
            _warned_envs.add(env_name)
            logger.info(
                "config: %s is set. Consider migrating to config.json via "
                "`maxim config set %s <value>` (env vars deprecated in 1.1).",
                env_name,
                field_path,
            )

        return env_value, "env"

    if config_value is not None:
        return config_value, "config"

    return _builtin_default(field_path), "default"


def _reset_warned_envs() -> None:
    """Test-only helper: clear the deprecation-INFO dedupe set.

    Production code must NOT call this — the "fire once per startup"
    semantics are load-bearing to prevent per-request log spam in
    lane-resolution paths.
    """
    _warned_envs.clear()


def resolve_api_key_ref(ref: str | None) -> str | None:
    """Resolve a ``lanes.<tier>.remote_api_key_ref`` value to the actual
    key string.

    Two resolution modes per the cross-confirmed I-3 + IM3 fold (inline
    plaintext rejected at load time):

    - **File path** (starts with ``/`` or ``~``): read the file as text.
      Returns the stripped contents. ``None`` if the file is missing or
      unreadable. ``maxim doctor`` reports the missing/wrong-mode case
      eagerly.
    - **Keyring URI** (``keyring:<service>:<account>``): resolves via
      :mod:`keyring`. ``None`` if the keyring package is not installed
      or the entry is absent — does not raise (per I-1 fold —
      ``maxim doctor`` / ``maxim config get`` must remain runnable when
      keyring is missing).

    Returns ``None`` when ``ref`` is ``None`` / empty / unresolvable.
    Callers that need a loud failure on missing key should branch on
    the ``None`` return and raise their own typed exception (e.g.,
    :class:`maxim.models.language.types.BackendAuthFailed` at lane
    backend construction time).
    """
    if not ref:
        return None
    if ref.startswith("/") or ref.startswith("~"):
        try:
            expanded = Path(os.path.expanduser(ref))  # never raises: Path.expanduser does for an unknown ~user
            if not expanded.is_file():
                return None
            return expanded.read_text(encoding="utf-8-sig").strip() or None  # -sig: a BOM is not key
        except UnicodeDecodeError:
            # Unreadable as the docstring means it: no key, said out loud (a UTF-16 file from PowerShell, say).
            # `maxim doctor` names the file; the log names neither the path nor any of its bytes.
            logger.warning(
                "config: a lanes.*.remote_api_key_ref key file is not UTF-8 text, so no key is used; "
                "re-save it as plain UTF-8 (`maxim doctor` names the file)."
            )
            return None
        except OSError as e:
            # Log the failure category, not the path — paths can encode
            # operator filesystem layout that's not for the log file.
            # The value the function received is a REFERENCE (file path),
            # not the secret itself; the cross-confirmed I-3/IM3 fold
            # forbids inline secrets in this position. CodeQL's data-
            # flow analysis flags this because the surrounding function
            # name contains "api_key", but `ref` is metadata, not key.
            logger.debug(
                "resolve_api_key_ref: failed to read file-mode reference: %s",
                type(e).__name__,
            )
            return None
    if ref.startswith("keyring:"):
        try:
            import keyring as _keyring  # type: ignore[import-untyped]
        except ImportError:
            logger.warning(
                "config: lanes.*.remote_api_key_ref uses keyring but the "
                "keyring package is not installed (run `pip install keyring`)."
            )
            return None
        parts = ref.split(":", 2)
        if len(parts) < 3:
            return None
        _, service, account = parts
        try:
            return _keyring.get_password(service, account) or None
        except Exception as e:
            # Log the failure category, not the URI — service+account
            # can be operator metadata. `ref` is a REFERENCE, not the
            # key itself.
            logger.warning("config: keyring lookup failed: %s", type(e).__name__)
            return None
    # Inline key (legacy env-var semantics): when the value isn't a
    # file path or keyring URI, treat it as an already-resolved key.
    # config.json values are validated at load time to reject this
    # shape per the cross-confirmed I-3/IM3 fold; this branch only
    # fires for values that came from env. Returning the value as-is
    # preserves the pre-C4 MAXIM_LANE_<TIER>_REMOTE_API_KEY semantics
    # where the env var directly holds the inline key.
    return ref.strip() or None


# ─────────────────────────────────────────────────────────────────────────────
# Schema validation + JSON parsing (I-6 + IM4 folds tied to _format_version)
# ─────────────────────────────────────────────────────────────────────────────


def _check_format_version(data: dict[str, Any]) -> tuple[str, bool]:
    """Read ``_format_version`` from the parsed config and classify it.

    Returns ``(version_string, is_future_minor)`` where
    ``is_future_minor`` is True when the file declares a newer minor
    version than the loader knows but the major version matches —
    triggering the I-6/IM4 forward-compat tolerance for unknown keys.

    Raises :class:`~maxim.exceptions.ConfigJsonTooNew` on a future major (the breaking case per CC1) and
    :class:`~maxim.exceptions.ConfigJsonInvalid` on a malformed version, so the config writer's callers
    (``config set``/``unset``) print the same fix as a load does.

    **Post-implementation Architecture #1 fold:** the version-string
    extraction routes through :func:`maxim.utils.format_version.check_format_version`,
    the canonical helper per CC1. This wraps it with the
    major.minor classification needed for the I-6/IM4 unknown-key
    forward-compat rule. The pre-fold code rolled its own version
    extraction, silently bypassing CC1's fail-loud-on-stale-conflict
    semantics — exactly the "two parallel implementations of a
    freeze-critical contract" pattern CLAUDE.md targets.
    """
    from maxim.utils.format_version import (
        LEGACY_VERSION,
        check_format_version,
    )

    # Type-check the raw field BEFORE routing through the canonical
    # helper. A non-string value (e.g., ``_format_version: 1.0`` as a
    # number) is most likely an operator typo and should fail loudly —
    # the canonical helper at maxim.utils.format_version treats non-
    # string values as "missing" (returns LEGACY_VERSION). For
    # config.json specifically we want stricter behavior because the
    # file is CLI-canonical and the CLI never writes a non-string
    # version.
    from maxim.exceptions import ConfigJsonInvalid

    raw_field = data.get("_format_version")
    if raw_field is not None and (not isinstance(raw_field, str) or not raw_field):
        raise ConfigJsonInvalid(f"config.json: _format_version must be a non-empty string, got {raw_field!r}")

    # check_format_version returns a string version or LEGACY_VERSION
    # when the field is absent. We treat absent as "same as loader"
    # for our minor-version classification (the C1 contract says
    # empty/missing config returns defaults — same as a 1.0 file with
    # no payload).
    raw = check_format_version(data, "config_json", log=logger)
    if raw == LEGACY_VERSION:
        # Pre-1.0 file or absent field: treated as the loader's own version, as the comment above
        # promises (it read the global FORMAT_VERSION, "1.0", which only matched while the two were
        # equal, #856).
        raw = CONFIG_FORMAT_VERSION

    # Parse major.minor; tolerate trailing patch/identifiers via splitting.
    try:
        major_str, minor_str, *_ = raw.split(".") + ["0"]
        major = int(major_str)
        minor = int(minor_str)
    except (ValueError, IndexError) as e:
        raise ConfigJsonInvalid(
            f"config.json: _format_version {raw!r} is not a valid major.minor version string"
        ) from e

    known_major, known_minor = (int(p) for p in CONFIG_FORMAT_VERSION.split(".")[:2])

    if major > known_major:
        from maxim.exceptions import ConfigJsonTooNew

        raise ConfigJsonTooNew(
            f"config.json: _format_version {raw!r} is a future major version "
            f"(loader knows {CONFIG_FORMAT_VERSION}). Major version bumps are "
            f"breaking per CC1 — upgrade Maxim to read it."
        )
    if major < known_major:
        # Older major — for 1.x there is no 0.x case to handle; the
        # file simply predates the loader's known version. The format-
        # version check_format_version helper in utils/ would warn
        # once; here we accept and treat unknown keys strictly because
        # the file is implicitly older not newer.
        return raw, False

    is_future_minor = minor > known_minor
    return raw, is_future_minor


def _parse_lane_tier(
    section: Any,
    path: str,
    *,
    tolerate_unknown: bool,
) -> LaneTierConfig:
    """Parse a single ``lanes.<tier>`` section into :class:`LaneTierConfig`.

    The escape-hatch ``extra`` dict gathers any unknown keys; per CC3
    path (a) the values must be JSON-serializable but the dict has no
    typed schema. ``tolerate_unknown`` is unused here (the whole point
    of path (a) is that unknown keys go to ``extra``); it's accepted
    for signature symmetry with :func:`_parse_typed_section`.
    """
    del tolerate_unknown  # always tolerant for escape-hatch sections
    if section is None:
        return LaneTierConfig()
    if not isinstance(section, dict):
        raise ConfigurationError(f"config.json: {path} must be a mapping, got {type(section).__name__}")

    declared = {"remote_url", "remote_model", "remote_api_key_ref", "timeout_s", "placement"}
    extra: dict[str, Any] = {k: v for k, v in section.items() if k not in declared}

    remote_url = section.get("remote_url")
    remote_model = section.get("remote_model")
    remote_api_key_ref = section.get("remote_api_key_ref")
    timeout_s = section.get("timeout_s")

    for fname, fval in (
        ("remote_url", remote_url),
        ("remote_model", remote_model),
        ("remote_api_key_ref", remote_api_key_ref),
    ):
        if fval is not None and not isinstance(fval, str):
            raise ConfigurationError(f"config.json: {path}.{fname} must be a string or null, got {type(fval).__name__}")

    if timeout_s is not None:
        if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)):
            raise ConfigurationError(
                f"config.json: {path}.timeout_s must be a number or null, got {type(timeout_s).__name__}"
            )
        # LaneTierConfig.__post_init__ rejects ≤ 0; surface here at parse
        # time with a clearer JSON-context message before construction.
        if timeout_s <= 0:
            raise ConfigurationError(
                f"config.json: {path}.timeout_s must be positive, got {timeout_s}. "
                f"Use null (or omit) for the backend default."
            )
        timeout_s = float(timeout_s)

    if isinstance(remote_api_key_ref, str):
        remote_api_key_ref = _validate_api_key_ref(remote_api_key_ref, f"{path}.remote_api_key_ref")

    placement = _parse_lane_tier_placement(section.get("placement"), f"{path}.placement")

    return LaneTierConfig(
        remote_url=remote_url,
        remote_model=remote_model,
        remote_api_key_ref=remote_api_key_ref,
        timeout_s=timeout_s,
        placement=placement,
        extra=extra,
    )


def _parse_lane_tier_placement(raw: Any, path: str) -> tuple[LaneTierPlacement, ...]:
    """Parse a ``lanes.<tier>.placement`` array into ``LaneTierPlacement``s.

    ``None`` / absent → ``()`` (derive from the legacy remote_* fields). Each
    entry is a mapping with a required ``origin`` (``local``/``cloud``/``peer``)
    and optional ``model`` / ``url`` / ``api_key_ref`` / ``timeout_s``. Origin
    value + types + api_key_ref are validated here with JSON context. Field
    coherence (PEER needs url, LOCAL needs model, CLOUD needs url-or-model) is
    ALSO enforced here — config.json is the first external producer of explicit
    placements, so the "loud at load" discipline must cover it (the 3a fence
    removal owed this). The single source of truth for the coherence rule is
    ``worker_pool.validate_placement_coherence``; we run it on a throwaway
    ``ProviderPlacement`` (coherence is independent of the resolved api_key) and
    re-raise its ``ValueError`` as a config-layer ``ConfigurationError``.
    """
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise ConfigurationError(f"config.json: {path} must be a list, got {type(raw).__name__}")

    # Single source of truth for the origin↔field coherence rule (lazy import
    # keeps config_loader's module-level surface lean; same package layer, no
    # cycle — worker_pool does not import config_loader).
    from maxim.runtime.worker_pool import Origin, ProviderPlacement, validate_placement_coherence

    entries: list[LaneTierPlacement] = []
    for i, item in enumerate(raw):
        ipath = f"{path}[{i}]"
        if not isinstance(item, dict):
            raise ConfigurationError(f"config.json: {ipath} must be a mapping, got {type(item).__name__}")

        origin = item.get("origin")
        if not isinstance(origin, str) or origin not in _VALID_PLACEMENT_ORIGINS:
            raise ConfigurationError(
                f"config.json: {ipath}.origin must be one of {sorted(_VALID_PLACEMENT_ORIGINS)}, got {origin!r}"
            )

        for fname in ("model", "url", "api_key_ref"):
            fval = item.get(fname)
            if fval is not None and not isinstance(fval, str):
                raise ConfigurationError(
                    f"config.json: {ipath}.{fname} must be a string or null, got {type(fval).__name__}"
                )

        timeout_s = item.get("timeout_s")
        if timeout_s is not None:
            if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)):
                raise ConfigurationError(
                    f"config.json: {ipath}.timeout_s must be a number or null, got {type(timeout_s).__name__}"
                )
            if timeout_s <= 0:
                raise ConfigurationError(f"config.json: {ipath}.timeout_s must be positive, got {timeout_s}.")
            timeout_s = float(timeout_s)

        api_key_ref = item.get("api_key_ref")
        if isinstance(api_key_ref, str):
            api_key_ref = _validate_api_key_ref(api_key_ref, f"{ipath}.api_key_ref")

        # Coherence: surface the runtime validator's ValueError as a config-
        # layer ConfigurationError with JSON context (config errors must
        # present uniformly as ConfigurationError at load).
        try:
            validate_placement_coherence(
                ProviderPlacement(origin=Origin(origin), model=item.get("model"), url=item.get("url")),
                where=f"config.json: {ipath}",
            )
        except ValueError as e:
            raise ConfigurationError(str(e)) from e

        declared = _LANE_TIER_PLACEMENT_DECLARED_FIELDS
        entry_extra = {k: v for k, v in item.items() if k not in declared}
        entries.append(
            LaneTierPlacement(
                origin=origin,
                model=item.get("model"),
                url=item.get("url"),
                api_key_ref=api_key_ref,
                timeout_s=timeout_s,
                extra=entry_extra,
            )
        )
    return tuple(entries)


def _parse_typed_section(
    section: Any,
    section_path: str,
    section_cls: type,
    *,
    tolerate_unknown: bool,
) -> Any:
    """Generic shape-frozen section parser.

    Tied to ``_format_version`` per I-6 + IM4 fold:
    ``tolerate_unknown=True`` (future-minor case) logs WARNING and
    drops unknown keys; ``tolerate_unknown=False`` (same-version case)
    raises :class:`ConfigurationError` to surface typos.
    """
    if section is None:
        return section_cls()
    if not isinstance(section, dict):
        raise ConfigurationError(f"config.json: {section_path} must be a mapping, got {type(section).__name__}")

    known_fields = {f.name for f in fields(section_cls)}
    unknown = set(section.keys()) - known_fields
    if unknown:
        if tolerate_unknown:
            logger.warning(
                "config.json: %s has unknown key(s) %s — tolerated because "
                "_format_version is a future minor. Loader will ignore them.",
                section_path,
                sorted(unknown),
            )
        else:
            raise ConfigurationError(
                f"config.json: {section_path} has unknown key(s) "
                f"{sorted(unknown)}; valid keys are {sorted(known_fields)}"
            )

    kwargs: dict[str, Any] = {}
    for fld in fields(section_cls):
        if fld.name not in section:
            continue
        raw = section[fld.name]
        path = f"{section_path}.{fld.name}"
        kwargs[fld.name] = _coerce_json_field(raw, path, fld.type)

    return section_cls(**kwargs)


def _coerce_json_field(raw: Any, field_path: str, expected_type: Any) -> Any:
    """Validate and coerce a JSON-parsed value against the dataclass field type.

    This is the JSON path — env-var coercion is in
    :func:`_coerce_for_field`. JSON already gives us typed values
    (bool, int, float, str, None), so the work here is mostly range +
    enum + api_key_ref validation.
    """
    # Treat the type as a string annotation; ``get_type_hints`` would
    # work but introduces ForwardRef churn at module import time.
    type_str = str(expected_type)

    if raw is None:
        if "| None" in type_str or "Optional" in type_str:
            return None
        raise ConfigurationError(f"config.json: {field_path}: null not allowed")

    # bool — note: ``int`` matches ``"int"`` substring, so check bool
    # FIRST and use a word-boundary-ish match. ``"bool"`` only ever
    # appears in bool / bool | None annotations.
    if expected_type is bool or "bool" in type_str:
        if not isinstance(raw, bool):
            raise ConfigurationError(f"config.json: {field_path}: expected bool, got {type(raw).__name__}")
        return raw

    # float — check BEFORE int because ``"int"`` is a substring of
    # ``"int | None"`` but NOT of ``"float | None"``. Also Python's
    # ``isinstance(x, float)`` rejects ints, so use the explicit
    # int-or-float test below.
    if expected_type is float or "float" in type_str:
        if not isinstance(raw, (int, float)) or isinstance(raw, bool):
            raise ConfigurationError(f"config.json: {field_path}: expected float, got {type(raw).__name__}")
        return _range_check_float(float(raw), field_path)

    # int with range
    if expected_type is int or "int" in type_str:
        if not isinstance(raw, int) or isinstance(raw, bool):
            raise ConfigurationError(f"config.json: {field_path}: expected int, got {type(raw).__name__}")
        return _range_check_int(raw, field_path)

    # tuple[str, ...] — checked BEFORE str because ``"str"`` is a substring
    # of the annotation. JSON carries these as lists of strings.
    if type_str.startswith("tuple[str"):
        if not isinstance(raw, list) or not all(isinstance(item, str) for item in raw):
            raise ConfigurationError(f"config.json: {field_path}: expected a list of strings, got {raw!r}")
        return tuple(dict.fromkeys(item.strip() for item in raw if item.strip()))

    # str + str | None + Literal[...] (Literal annotations are all
    # string-valued enums in this schema)
    if expected_type is str or "str" in type_str or type_str.startswith("Literal["):
        if not isinstance(raw, str):
            raise ConfigurationError(f"config.json: {field_path}: expected string, got {type(raw).__name__}")
        # Enum subsets
        if field_path == "role":
            return _coerce_role(raw, field_path)
        if field_path == "llm.backend":
            return _coerce_enum(raw, field_path, _VALID_BACKENDS)
        if field_path == "cloud.redaction_policy":
            return _coerce_enum(raw, field_path, _VALID_REDACTION_POLICIES)
        if field_path == "memory.strategy":
            return _coerce_enum(raw, field_path, _VALID_MEMORY_STRATEGIES)
        if field_path == "console.agent_id":
            return coerce_agent_id(raw, field_path)
        return raw

    raise ConfigurationError(
        f"config.json: {field_path}: unhandled type {expected_type!r} (loader bug — please report)"
    )


def _range_check_int(value: int, field_path: str) -> int:
    """Apply per-field range constraints to a JSON-parsed int."""
    if field_path == "llm.n_ctx" and value < 256:
        raise ConfigurationError(f"config.json: {field_path}={value} below minimum 256")
    if (
        field_path
        in {
            "cloud.max_lanes",
            "proxy.max_concurrent",
            "proxy.rate_limit_rpm",
        }
        and value < 0
    ):
        raise ConfigurationError(f"config.json: {field_path}={value} below minimum 0")
    if field_path == "auto_spawn.port" and not (1 <= value <= 65535):
        raise ConfigurationError(f"config.json: {field_path}={value} must be in 1..65535")
    if field_path == "auto_spawn.timeout_s" and value < 1:
        raise ConfigurationError(f"config.json: {field_path}={value} below minimum 1")
    if field_path == "console.max_input_chars" and value < 1:
        raise ConfigurationError(f"config.json: {field_path}={value} below minimum 1")
    if (
        field_path in {"llm.max_response_tokens", "llm.deliberation_max_cycles", "voice.max_actions_per_minute"}
        and value < 1
    ):
        raise ConfigurationError(f"config.json: {field_path}={value} below minimum 1")
    return value


def _range_check_float(value: float, field_path: str) -> float:
    """Apply per-field range constraints to a JSON-parsed float."""
    if field_path in {"cloud.session_budget_usd", "data.budget_gb"} and value < 0:
        raise ConfigurationError(f"config.json: {field_path}={value} below minimum 0.0")
    # Finite and positive: a zero budget would skip every wait, and NaN passes a ``< 0`` check.
    if field_path == "console.stop_budget_s" and not (0 < value < float("inf")):
        raise ConfigurationError(f"config.json: {field_path}={value} must be a finite number of seconds above 0")
    # ``not (value > 0)`` rather than ``value <= 0``, so a NaN is refused too: every comparison
    # with NaN is False, so the obvious spelling lets it straight through.
    if field_path == "memory.s_base" and not value > 0:
        raise ConfigurationError(f"config.json: {field_path}={value} must be finite and positive (S divides dt)")
    if field_path == "memory.k" and not value >= 0:
        raise ConfigurationError(f"config.json: {field_path}={value} must be finite and non-negative")
    return value


def _parse_lanes_section(section: Any, tolerate_unknown: bool) -> LanesConfigSection:
    """Parse the ``lanes`` section.

    Tier names are FROZEN per the existing lane-tier-names invariant
    (``large``, ``medium``, ``small``). Unknown tier names always
    raise :class:`ConfigurationError`, regardless of
    ``_format_version`` — even a future-minor writer cannot introduce
    a new tier without a major bump (per the LanesConfigSection CC3
    docstring).
    """
    del tolerate_unknown  # tier names are stricter than the version gate
    if section is None:
        return LanesConfigSection()
    if not isinstance(section, dict):
        raise ConfigurationError(f"config.json: lanes must be a mapping, got {type(section).__name__}")

    unknown_tiers = set(section.keys()) - _VALID_TIER_NAMES
    if unknown_tiers:
        raise ConfigurationError(
            f"config.json: lanes has unknown tier name(s) {sorted(unknown_tiers)}; "
            f"valid tier names are {sorted(_VALID_TIER_NAMES)} (FROZEN per the "
            f"lane-tier-names invariant). Adding a new tier requires a major "
            f"_format_version bump."
        )

    return LanesConfigSection(
        large=_parse_lane_tier(section.get("large"), "lanes.large", tolerate_unknown=False),
        medium=_parse_lane_tier(section.get("medium"), "lanes.medium", tolerate_unknown=False),
        small=_parse_lane_tier(section.get("small"), "lanes.small", tolerate_unknown=False),
    )


def config_field_paths() -> frozenset[str]:
    """Every leaf field path of THIS build's config schema (``llm.n_ctx``, ``lanes.large.remote_url``):
    the fields a preserved setting may be restored into (#974)."""
    from dataclasses import fields as _fields
    from dataclasses import is_dataclass

    out: set[str] = set()

    def walk(obj: Any, prefix: str) -> None:
        for f in _fields(obj):
            if f.name.startswith("_"):
                continue
            value = getattr(obj, f.name)
            if is_dataclass(value):
                walk(value, f"{prefix}{f.name}.")
            else:
                out.add(f"{prefix}{f.name}")

    walk(MaximConfig(), "")
    return frozenset(out)


def unknown_config_entries(data: dict[str, Any]) -> dict[str, Any]:
    """The settings in a raw config dict that THIS build's schema does not know (#974), as dotted paths.

    Top-level keys that are not ``MaximConfig`` fields, and fields inside a known section that the
    section does not declare. ``lanes`` is skipped: its tiers keep unknown keys in their own ``extra``.
    ``_format_version`` is never an entry.
    """
    from dataclasses import fields as _fields
    from dataclasses import is_dataclass

    known = {f.name: f for f in _fields(MaximConfig) if not f.name.startswith("_")}
    defaults = MaximConfig()
    out: dict[str, Any] = {}
    for key, value in data.items():
        if key == "_format_version":
            continue
        if key not in known:
            out[key] = value
            continue
        section_default = getattr(defaults, key)
        if key == "lanes" or not is_dataclass(section_default) or not isinstance(value, dict):
            continue
        section_fields = {f.name for f in _fields(section_default)}
        for sub, sub_value in value.items():
            if sub not in section_fields:
                out[f"{key}.{sub}"] = sub_value
    return out


def _parse_config_dict(data: dict[str, Any]) -> MaximConfig:
    """Validate and parse a JSON-decoded dict into :class:`MaximConfig`.

    Tied to ``_format_version`` per I-6 + IM4 fold — the same-version
    case rejects unknown keys at every level; the future-minor case
    tolerates them. Future major raises :class:`ConfigurationError`.
    """
    if not isinstance(data, dict):
        raise ConfigurationError(f"config.json: root must be a JSON object, got {type(data).__name__}")

    version, is_future_minor = _check_format_version(data)

    known_top_level = {f.name for f in fields(MaximConfig)}
    unknown_top = set(data.keys()) - known_top_level
    if unknown_top:
        if is_future_minor:
            logger.warning(
                "config.json: unknown top-level key(s) %s tolerated because "
                "_format_version=%r is a future minor (loader knows %s).",
                sorted(unknown_top),
                version,
                CONFIG_FORMAT_VERSION,
            )
        else:
            raise ConfigurationError(
                f"config.json: unknown top-level key(s) {sorted(unknown_top)}; valid keys are {sorted(known_top_level)}"
            )

    # Parse role at top level
    role_raw = data.get("role")
    if role_raw is None:
        role: str | None = None
    elif isinstance(role_raw, str):
        role = _coerce_role(role_raw, "role")
    else:
        raise ConfigurationError(f"config.json: role must be a string or null, got {type(role_raw).__name__}")

    llm = _parse_typed_section(data.get("llm"), "llm", LLMConfigSection, tolerate_unknown=is_future_minor)
    lanes = _parse_lanes_section(data.get("lanes"), tolerate_unknown=is_future_minor)
    cloud = _parse_typed_section(data.get("cloud"), "cloud", CloudConfigSection, tolerate_unknown=is_future_minor)
    proxy = _parse_typed_section(data.get("proxy"), "proxy", ProxyConfigSection, tolerate_unknown=is_future_minor)
    auto_spawn = _parse_typed_section(
        data.get("auto_spawn"),
        "auto_spawn",
        AutoSpawnConfigSection,
        tolerate_unknown=is_future_minor,
    )
    data_section = _parse_typed_section(data.get("data"), "data", DataConfigSection, tolerate_unknown=is_future_minor)
    sim = _parse_typed_section(data.get("sim"), "sim", SimConfigSection, tolerate_unknown=is_future_minor)
    # `console` was MISSING here: the section is declared on MaximConfig (so
    # `console` passed the unknown-top-level-key check) and writable via
    # `maxim config set`, but was silently dropped at parse — leaving
    # console.port and console.ui_dist permanently at their defaults. The
    # documented config path for the Console UI bundle was dead, and the
    # packaged-bundle fallback MASKED it (a bare `maxim serve` still served a
    # UI, just never the configured one).
    console = _parse_typed_section(
        data.get("console"), "console", ConsoleConfigSection, tolerate_unknown=is_future_minor
    )
    tools = _parse_typed_section(data.get("tools"), "tools", ToolsConfigSection, tolerate_unknown=is_future_minor)
    memory = _parse_typed_section(data.get("memory"), "memory", MemoryConfigSection, tolerate_unknown=is_future_minor)
    voice = _parse_typed_section(data.get("voice"), "voice", VoiceConfigSection, tolerate_unknown=is_future_minor)
    doctor = _parse_typed_section(data.get("doctor"), "doctor", DoctorConfigSection, tolerate_unknown=is_future_minor)

    return MaximConfig(
        _format_version=version,
        role=role,  # type: ignore[arg-type]
        llm=llm,
        lanes=lanes,
        cloud=cloud,
        proxy=proxy,
        auto_spawn=auto_spawn,
        data=data_section,
        sim=sim,
        console=console,
        tools=tools,
        memory=memory,
        voice=voice,
        doctor=doctor,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Public loader entry point + lazy singleton + IM5 auto-migration shim
# ─────────────────────────────────────────────────────────────────────────────


_loaded_config: MaximConfig | None = None
# Bumped by every invalidate_config_cache(): a consumer that derived state from config.json (the lane env
# projection, lane_backends._apply_lane_config_to_env) re-derives it when the generation it used has moved (#1411).
_config_generation: int = 0
# Re-entrant: get_config's first load can run the peer.yml migration, whose write (write_migration_seed) calls
# invalidate_config_cache on this same thread; a plain Lock hung that process forever.
_loaded_config_lock = threading.RLock()
_loaded_config_path: Path | None = None

# IM5 fold: track whether the peer.yml → config.json migration has been
# attempted in this process. Idempotent — once attempted, subsequent
# load_config() calls skip the check. Tests reset via reset_config_cache().
_migration_attempted: bool = False


def _peer_yml_owed(target: Path) -> Any:
    """The peer.yml whose migration into ``target`` is still owed, or None when the migration does not apply.

    Applies iff:
    - ``config.json`` does NOT exist at ``target``
    - ``peer.yml`` exists at the canonical location
    - cloudflared config does NOT exist (preserves the legitimate
      leader-with-stale-peer.yml case per the C3 seven-rank order;
      a leader machine should never have its role auto-flipped to peer)

    Writes nothing. A definitive "does not apply" is remembered for the process (``_migration_attempted``); a
    migration still owed is not, so a failed attempt is tried again by the next config read or write. A config dir
    that cannot be searched raises :class:`ConfigDirUnreadable` (#1403).
    """
    global _migration_attempted
    if _migration_attempted:
        return
    if _config_lock_key(target) != _config_lock_key(config_path()):
        # The migration is peer.yml → the canonical config.json only: another file never owes it, and reading or
        # writing one says nothing about the canonical one (no flag).
        return

    from maxim.utils.paths import config_file_present

    if config_file_present(target):
        # Not applicable — config.json already exists. Set the flag so
        # we don't repeatedly stat the file on every load_config call.
        _migration_attempted = True
        return

    # No peer.yml: not applicable, decided before anything else is imported (the common case). lstat, not stat: only
    # a definitely missing entry counts here; a symlink (even a looping one) or an entry that cannot be lstat'd goes
    # on to the leader check and the reader below, so a leader never refuses over a peer.yml it cannot read.
    from maxim.peer.config import peer_config_path, read_peer_config_or_raise

    try:
        os.lstat(peer_config_path())
    except (FileNotFoundError, NotADirectoryError):
        _migration_attempted = True
        return
    except OSError as e:
        logger.debug("config: peer.yml cannot be lstat'd (%s); the leader check and the reader decide", e)

    # Cloudflared check (preserves leader case), BEFORE peer.yml is read: on a leader the migration never
    # applies, so a stale peer.yml it cannot read must not refuse its config writes.
    # (It handles an unreadable candidate itself, like role detection's rank 4; a failure here is a defect, never
    # "not a leader".)
    from maxim.runtime.role import _cloudflared_config_exists

    if _cloudflared_config_exists() is not None:
        logger.debug(
            "config: cloudflared config present (a leader); "
            "skipping the peer.yml auto-migration (preserves leader case per IM5 fold)."
        )
        _migration_attempted = True  # definitive — leader case
        return

    # Read peer.yml (a file removed since the check above reads as absent below)
    try:
        peer = read_peer_config_or_raise()
    except (OSError, UnicodeDecodeError, ConfigDirUnreadable) as e:
        # Owed but unreadable, not UTF-8 included (owner decision 2026-12-30): a write refuses, never ends the
        # migration unread. ConfigDirUnreadable here is peer.yml itself failing its stat (a looping symlink), as the
        # config dir was searched above (a dir locked since then warns this read; the next one raises there). The
        # reason names the OS error, never the host path.
        cause = e.__cause__ if isinstance(e, ConfigDirUnreadable) else e
        if isinstance(cause, UnicodeDecodeError):
            reason = "it is not UTF-8 text"
        elif isinstance(cause, OSError):
            reason = cause.strerror or type(cause).__name__
        else:
            reason = type(e).__name__
        raise PeerYmlMigrationUnavailable(
            f"peer.yml exists but cannot be read for the peer.yml → config.json migration: {reason}"
        ) from e
    except Exception as e:
        logger.debug("config: peer.yml read failed during migration check: %s", e)
        _migration_attempted = True  # not applicable
        return
    if peer is None:
        _migration_attempted = True  # not applicable
        return

    return peer


def _peer_yml_migration_seed(peer: Any) -> tuple[MaximConfig, frozenset[str]]:
    """What the migration writes for ``peer``: the config and its explicit paths (``role=peer`` plus the
    non-null ``lanes.large.{remote_url, remote_api_key_ref, remote_model}``).

    Writes the peer.yml API key to its key file (:func:`_peer_api_key_ref_for_migration`) but never config.json:
    the caller writes that, under the config file lock, after checking under that lock that it is still absent
    (``config_writer.write_migration_seed`` for a read, ``config_writer.mutate_config`` for a write). Raises
    :class:`PeerYmlMigrationUnavailable` when the key cannot be written.
    """
    migrated = MaximConfig(
        role="peer",
        lanes=LanesConfigSection(
            large=LaneTierConfig(
                remote_url=peer.url,
                remote_model=peer.model,
                # peer.yml stores the API key inline (legacy mode-0600
                # file). The migration writes a file-path reference to
                # the canonical api_key file so the config.json mode
                # stays 0644. Operators who hand-edited their peer.yml
                # to a different path can override post-migration via
                # `maxim config set lanes.large.remote_api_key_ref`.
                remote_api_key_ref=_peer_api_key_ref_for_migration(peer.api_key),
            ),
        ),
    )
    explicit = frozenset(
        {"role"}
        | {
            f"lanes.large.{name}"
            for name in ("remote_url", "remote_model", "remote_api_key_ref")
            if getattr(migrated.lanes.large, name) is not None
        }
    )
    return migrated, explicit


def _mark_peer_yml_migrated(written: Path) -> None:
    """Record a written migration for this process (later reads skip the check) and log it."""
    global _migration_attempted
    _migration_attempted = True
    logger.info(
        "config: auto-migrated peer.yml → %s (peer.yml preserved for 1.x compat, retired in 2.0)",
        written,
    )


def _maybe_migrate_from_peer_yml(target: Path) -> None:
    """IM5 fold auto-migration on a config READ: write a minimal ``config.json`` from ``peer.yml`` when the
    migration is owed (:func:`_peer_yml_owed`). peer.yml is left in place, never deleted by the shim.

    The write is ``config_writer.write_migration_seed``: under the config file lock it checks again that
    ``config.json`` is absent and writes only then, so it never overwrites a config another writer committed after
    the check here. A config WRITE migrates inside its own read-modify-write instead (``config_writer.mutate_config``),
    so the migrated leader and the write land as one file.

    Failures degrade gracefully: a migration that cannot be prepared or written logs a WARNING, writes nothing, and is
    tried again by the next config read or write; the caller's read still produces a valid config. Reached while
    this thread holds the config lock it raises :class:`ConfigLockHeld` (``config_writer._config_file_lock``).
    """
    try:
        if _peer_yml_owed(target) is None:  # inside the try: an unreadable peer.yml warns on a read
            return
        # Local import, only once the migration is owed: the writer module would pull load_config back into a cycle
        # at module-init time, and a read that owes nothing imports nothing.
        from maxim.runtime.config_writer import write_migration_seed

        write_migration_seed(target)
    except PeerYmlMigrationUnavailable as e:
        logger.warning(
            "config: the peer.yml migration could not be prepared (%s); config.json is not written, and the next "
            "config read or write tries again.",
            e,
        )
    except OSError as e:
        logger.warning(
            "config: auto-migration write failed (%s); peer.yml stays the active routing source (compat read) "
            "until the next config read or write migrates it.",
            e,
        )


def _peer_api_key_ref_for_migration(api_key: str) -> str | None:
    """Write the peer.yml inline API key to ``~/.config/maxim/api_key``
    mode-0600 and return a file-path reference.

    If the canonical api_key file already exists with a DIFFERENT key,
    leave it alone and return None — the operator has a key file path
    already and we should not silently clobber it. A subsequent
    ``maxim config set lanes.large.remote_api_key_ref`` can wire the
    explicit reference.

    A key that cannot be written raises :class:`PeerYmlMigrationUnavailable`: the migration is not prepared
    without it (a config write refuses, a config read warns; owner decision 2026-12-30).
    """
    if not api_key:
        return None
    try:
        api_key_path = config_path().parent / "api_key"
        if api_key_path.exists():
            try:
                existing = api_key_path.read_text(encoding="utf-8").strip()
            except OSError:
                existing = ""
            if existing and existing != api_key.strip():
                # Existing different key — don't clobber. Operator
                # follow-up needed.
                logger.warning(
                    "config: peer.yml api_key differs from existing %s; "
                    "leaving the file alone. Run `maxim config set "
                    "lanes.large.remote_api_key_ref <path>` to wire a "
                    "reference manually.",
                    api_key_path,
                )
                return None
            # Same content already — just reference it
            return str(api_key_path)
        from maxim.utils.atomic_io import atomic_write_secret

        api_key_path.parent.mkdir(parents=True, exist_ok=True)
        # Post-implementation Executor C3 fold (umask race): on a
        # brand-new file ``atomic_write_secret`` inherits the
        # caller's umask, which is typically 0o022 — exposing the
        # API key as world-readable during the brief window between
        # the write and the subsequent chmod. Tighten the umask to
        # 0o077 around the write so the file is created at 0o600
        # from the start. Restore the original umask afterward.
        original_umask = os.umask(0o077)
        try:
            atomic_write_secret(str(api_key_path), api_key.strip() + "\n")
        finally:
            os.umask(original_umask)
        # Defensive chmod for the resave case (an existing file at a
        # wider mode wouldn't be re-tightened by the umask change).
        try:
            api_key_path.chmod(0o600)
        except OSError:
            pass
        return str(api_key_path)
    except OSError as e:
        raise PeerYmlMigrationUnavailable(
            "the peer.yml API key cannot be written to its key file (api_key, beside config.json) for the peer.yml → "
            f"config.json migration: {e.strerror or type(e).__name__}"
        ) from e


def _read_config_json(path: Path) -> dict[str, Any] | None:
    """config.json's parsed JSON object, or None when the file is absent or empty: the one read :func:`load_config`,
    :func:`engage_offline_if_configured` and the config writer share. Raises
    :class:`~maxim.exceptions.ConfigJsonUnreadable` on an unreadable file, invalid JSON or a root that is not an
    object (V20 refuses all three before any command: whether such a file means offline is unknowable)."""
    from maxim.utils.paths import config_file_present

    if not config_file_present(path):
        return None

    from maxim.exceptions import ConfigJsonUnreadable

    try:
        raw = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as e:  # not UTF-8 is unreadable too: typed, not a raw traceback
        raise ConfigJsonUnreadable(f"config.json: failed to read {path}: {e}") from e

    stripped = raw.strip()
    if not stripped:
        return None

    try:
        data = json.loads(stripped)
    except json.JSONDecodeError as e:
        raise ConfigJsonUnreadable(
            f"config.json: invalid JSON at {path} (line {e.lineno}, col {e.colno}): {e.msg}"
        ) from e
    except (ValueError, RecursionError) as e:  # an integer past the digit limit, or nesting past the recursion limit
        raise ConfigJsonUnreadable(f"config.json: invalid JSON at {path}: {e}") from e
    if not isinstance(data, dict):  # a literal `null`, a list, a number: a file, never the defaults, never a setting
        got = "null" if data is None else type(data).__name__
        raise ConfigJsonUnreadable(f"config.json: root must be a JSON object, got {got} at {path}")
    return data


def load_config(path: Path | None = None) -> MaximConfig:
    """Read ``config.json`` from disk, validate, return :class:`MaximConfig`.

    Returns a defaults-only :class:`MaximConfig` when the file is
    missing or empty. Raises :class:`~maxim.exceptions.ConfigJsonUnreadable`
    when the file cannot be read or parsed (a root that is not an object included),
    :class:`~maxim.exceptions.ConfigJsonInvalid` when it fails validation,
    and :class:`~maxim.exceptions.ConfigJsonTooNew` on a future-major version.

    Triggers the IM5 fold auto-migration shim (peer.yml → config.json)
    on first call when conditions match — see
    :func:`_maybe_migrate_from_peer_yml`.

    Does NOT cache. For the lazily-cached production singleton use
    :func:`get_config`.
    """
    effective_path = path if path is not None else config_path()

    # IM5 fold auto-migration runs BEFORE the read so first-startup
    # peer.yml-only setups get their data written to config.json and
    # subsequently picked up by the rest of this function. Idempotent —
    # the shim sets _migration_attempted and short-circuits on
    # subsequent calls.
    if _config_lock_held(effective_path):
        _refuse_under_config_lock(
            effective_path,
            f"load_config({effective_path}) was called while this thread holds that config file's lock: its peer.yml "
            "migration may write, and that write's lock would wait on this one forever",
        )
    _maybe_migrate_from_peer_yml(effective_path)
    return _read_config_without_migration(effective_path)


# The config files whose lock (``config_writer._config_file_lock``) the current thread holds. A second lock on the
# same path is a new descriptor whose ``flock`` waits on the first forever, so a nested take is refused instead.
_config_locks_held = threading.local()


def _config_lock_key(target: Path) -> str:
    """One key per file a write REPLACES: its directory's real path plus its own name. A config write replaces the
    name in place (``atomic_write_json`` renames over it, a symlinked ``config.json`` included, never writing through
    the link), so two spellings through a symlinked directory share one key and one lock file
    (``config_writer._lock_path_for`` is built from this key), and the lock file sits beside the name, never in a
    link's target directory (which may not be writable)."""
    path = os.path.abspath(str(target))
    return os.path.join(os.path.realpath(os.path.dirname(path)), os.path.basename(path))


def _config_lock_held(target: Path) -> bool:
    """Whether the current thread holds ``target``'s config file lock."""
    held: set[str] | None = getattr(_config_locks_held, "paths", None)
    if not held:  # no realpath on the hot read path when nothing is held
        return False
    return _config_lock_key(target) in held


def _refuse_under_config_lock(target: Path, message: str) -> NoReturn:
    """Raise :class:`ConfigLockHeld` for a config read or write reached under ``target``'s lock, and remember it for
    that lock: a broad handler may swallow the raise, so the held write refuses to commit afterwards
    (``config_writer._commit_locked``) instead of writing a config built on a defaulted read."""
    refused: set[str] = getattr(_config_locks_held, "refused", None) or set()
    _config_locks_held.refused = refused
    refused.add(_config_lock_key(target))
    raise ConfigLockHeld(message)


def _read_config_without_migration(path: Path) -> MaximConfig:
    """:func:`load_config` without the peer.yml migration: this read never writes.

    The read under the config file lock (``config_writer.mutate_config``, ``downgrade_config``), where
    :func:`load_config` refuses (:class:`ConfigLockHeld`).
    """
    data = _read_config_json(path)
    if data is None:
        return _with_explicit(MaximConfig(), frozenset())

    from maxim.exceptions import ConfigJsonInvalid, ConfigJsonTooNew

    try:
        config = _parse_config_dict(data)
    except ConfigJsonTooNew:
        raise
    except ConfigurationError as e:
        # Every failure of the validation step, typed once here so no reader can mistake it for "no config" (D1):
        # the read and parse step above keeps its own error, and a newer major format keeps ConfigJsonTooNew.
        raise ConfigJsonInvalid(str(e)) from e
    return _with_explicit(config, explicit_paths_of(data, config))


def get_config(path: Path | None = None) -> MaximConfig:
    """Return the process-wide lazy-cached :class:`MaximConfig`.

    The first call loads from ``path`` (or :func:`config_path` default)
    and caches; subsequent calls return the cached instance unless
    ``path`` differs from the cached one (then re-loads + re-caches
    under that new path).

    For test isolation use :func:`reset_config_cache` from the
    ``_isolate_config_json_env`` fixture in ``tests/conftest.py``.
    """
    global _loaded_config, _loaded_config_path
    with _loaded_config_lock:
        target = path if path is not None else config_path()
        if _config_lock_held(target):
            # A warm cache would answer without load_config's guard: the refusal must not depend on cache state.
            _refuse_under_config_lock(
                target, f"get_config({target}) was called while this thread holds that config file's lock"
            )
        if _loaded_config is None or _loaded_config_path != target:
            _loaded_config = load_config(target)
            _loaded_config_path = target
        return _loaded_config


def require_loadable_config() -> MaximConfig:
    """The run-start gate for config.json (D1): the config every reader will see, or the typed refusal.

    A file that fails validation raises :class:`~maxim.exceptions.ConfigJsonInvalid`, a newer major format
    :class:`~maxim.exceptions.ConfigJsonTooNew` (both in ``CONFIG_REFUSALS``: every run mode exits 2 naming the fix),
    an unreadable config dir :class:`~maxim.exceptions.ConfigDirUnreadable`, and a file that cannot be read or parsed
    :class:`~maxim.exceptions.ConfigJsonUnreadable`. Called first by ``cli._main_impl`` (every command but ``doctor``,
    ``config`` and a top-level ``--help``) and by :func:`engage_offline_and_require_loadable_config`."""
    return get_config()


def engage_offline_and_require_loadable_config() -> MaximConfig:
    """A command's or a library run's first step: the offline latch from ``llm.offline`` (V20, before any subprocess
    or socket), then :func:`require_loadable_config` (D1). The one startup helper for every entry that is not
    ``cli.main`` (which places the gate after its own exemptions): ``api._engage_offline``,
    ``lane_backends._router_build_preflight``, ``python -m maxim.models.download`` and ``selfy``'s ``__main__``."""
    engage_offline_if_configured()
    return require_loadable_config()


# The bound #974 gives refusal text (``config downgrade``/``restore-preserved`` print ``_safe(str(e), 400)``).
_REFUSAL_DISPLAY_LIMIT = 400


def config_refusal_display(e: BaseException) -> tuple[str, str | None]:
    """A config refusal's message and fix, each escaped and bounded for a terminal (#974's rule for text that can
    quote config.json: a validation error names the file's unknown keys and its offending values)."""
    from maxim.runtime.config_writer import safe_display  # lazy: config_writer imports this module

    fix = getattr(e, "fix_hint", None)
    return (
        safe_display(str(e), _REFUSAL_DISPLAY_LIMIT),
        safe_display(str(fix), _REFUSAL_DISPLAY_LIMIT) if fix else None,
    )


def module_main_config_refusal() -> int | None:
    """The startup step of a ``python -m`` entry that does not go through ``cli.main`` (``maxim.models.download``,
    ``selfy``): runs :func:`engage_offline_and_require_loadable_config`. On a refusal it prints the error and its fix
    to stderr, as ``maxim`` does, and returns exit code 2; otherwise None. One renderer, so no module main repeats it
    (D1, owner decision Q6)."""
    import sys

    try:
        engage_offline_and_require_loadable_config()
    except ConfigurationError as e:
        message, fix = config_refusal_display(e)
        print(f"✗ {message}" + (f"\n  → {fix}" if fix else ""), file=sys.stderr)
        return 2
    return None


def invalidate_config_cache() -> None:
    """Production-sanctioned invalidation of the lazy config singleton.

    Called by ``runtime/config_writer.py`` after every successful
    ``config.json`` write (post-merge review round, 2026-07-26): the
    singleton was designed for one-shot CLI processes, but ``maxim serve``
    is a long-lived process that both WRITES config (``/api/setup/*``) and
    rebuilds routers in-process (``/api/run``) — without invalidation the
    wizard's setup was silently inert until process restart (the next lane
    build read the stale cached config). Clears ONLY the singleton; the
    IM5 migration flag and env-warn dedup are startup-scoped and stay.
    The next :func:`get_config` re-loads from disk, and :func:`config_generation` moves, so state derived from
    the old config (the lane env projection) is re-derived on its next use (#1411).
    """
    global _loaded_config, _loaded_config_path, _config_generation
    with _loaded_config_lock:
        _loaded_config = None
        _loaded_config_path = None
        _config_generation += 1


def config_generation() -> int:
    """How many times config.json was invalidated in this process: a consumer that derived state from it records
    the value it used and re-derives when it moves (#1411)."""
    return _config_generation


def reset_config_cache() -> None:
    """Test-only helper: clear the lazy-loaded config singleton + the
    IM5 fold auto-migration idempotency flag.

    Pairs with :func:`_reset_warned_envs` for test isolation. Production
    code uses the narrower :func:`invalidate_config_cache` (writer-driven);
    only tests reset the migration flag.
    """
    global _loaded_config, _loaded_config_path, _migration_attempted
    with _loaded_config_lock:
        _loaded_config = None
        _loaded_config_path = None
        _migration_attempted = False


__all__ = [
    "CONFIG_FORMAT_VERSION",
    "AutoSpawnConfigSection",
    "CloudConfigSection",
    "DataConfigSection",
    "LaneTierConfig",
    "LanesConfigSection",
    "LLMConfigSection",
    "MaximConfig",
    "ProxyConfigSection",
    "ToolsConfigSection",
    "config_path",
    "get_config",
    "load_config",
    "invalidate_config_cache",
    "config_generation",
    "reset_config_cache",
    "resolve_api_key_ref",
    "resolve_setting",
]
