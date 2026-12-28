"""Cloud dispatch constants — pricing, model downgrades, JSON prompts.

Extracted from router.py for single-responsibility decomposition.
These are module-level constants and static config loaders used by LLMRouter.
"""

from __future__ import annotations

import math
import os
import threading
from typing import Any

from maxim.models.language.cost_tracker import CostTrackerConfig, ModelPricing
from maxim.models.language.types import RoutingPolicy


def _routing_cost_cap(env_name: str, config_value: float) -> float:
    """Resolve a routing cost cap: env override > config value.

    Env vars (``MAXIM_LLM_MAX_COST_PER_HOUR`` etc.) let a controlling harness
    relax the per-process internal cost gate when it enforces its own aggregate
    ceiling (e.g. benchmark_cross_session.py --cost-cap). A value of 0 means
    "unlimited" per the ``> 0`` guards in LLMRouter._budget_status /
    _complete_text. **Caveat for cloud:** setting *all* of
    max_cost_per_{request,hour,day,month} to 0 makes
    LLMRouter._validate_cloud_config disable cloud dispatch entirely ("cost
    limits missing" — a safety guard against unbounded cloud spend). To
    effectively disable the gate while keeping cloud enabled, set a large finite
    value instead of 0. Unparseable env values fall back to the config value.
    """
    raw = os.environ.get(env_name, "").strip()
    if not raw:
        return config_value
    try:
        value = float(raw)
    except ValueError:
        return config_value
    # ``max(0.0, nan)`` is 0.0, and a session cap of 0 means no cap: NaN is not an amount (#2043).
    return config_value if math.isnan(value) else max(0.0, value)


# ─── Default pricing table ──────────────────────────────────────────────
DEFAULT_PRICING: dict[str, ModelPricing] = {
    # Anthropic list prices (per 1M tokens): cache reads 0.1x input, cache writes (5-minute cache) 1.25x input.
    # Haiku 4.5 is $1/$5 and Opus 4.6 $5/$25; the table had $0.80/$4 (under-billing every Haiku call by 20%) and
    # $15/$75 (Opus 4.1's price, over-billing 3x so the caps tripped early).
    "claude-sonnet-4-6": ModelPricing(3.00, 15.00, 0.30, 3.75),
    "claude-haiku-4-5-20251001": ModelPricing(1.00, 5.00, 0.10, 1.25),
    "claude-opus-4-6": ModelPricing(5.00, 25.00, 0.50, 6.25),
    "gpt-4o": ModelPricing(2.50, 10.00, 1.25),
    "gpt-4o-mini": ModelPricing(0.15, 0.60, 0.075),
    # DeepSeek (per 1M tokens, USD; approximate standard-tier list prices —
    # input is the cache-MISS rate, cached_input is the cache-HIT rate).
    # Without an entry the cloud cost-gate excludes deepseek as "no pricing".
    "deepseek-chat": ModelPricing(0.27, 1.10, 0.07),
    "deepseek-reasoner": ModelPricing(0.55, 2.19, 0.14),
    "local": ModelPricing(0.0, 0.0, 0.0),
}

# ─── Model downgrade map for budget tiers ────────────────────────────────
MODEL_DOWNGRADE_MAP: dict[str, str] = {
    "claude-opus-4-6": "claude-sonnet-4-6",
    "claude-sonnet-4-6": "claude-haiku-4-5-20251001",
    "gpt-4o": "gpt-4o-mini",
    "gpt-4-turbo": "gpt-4o-mini",
}


# ─── Centralized JSON instruction prompts ────────────────────────────────
# Used across all LLM→JSON paths for consistency.  The quote-escaping
# guidance is critical for small/medium models (7B–14B) that embed
# narrative dialogue with unescaped double quotes.

JSON_RULES = (
    "CRITICAL JSON RULES:\n"
    "- Output ONLY valid JSON. No text before or after the JSON object.\n"
    '- Escape ALL double quotes inside string values with backslash: \\"  \n'
    '- Example: {"message": "She said \\"hello\\" to me"}\n'
    "- Never use unescaped double quotes inside a JSON string value.\n"
    "- If including dialogue or quotes, always backslash-escape them."
)

SYSTEM_TOOL_RESPONSE = (
    "You are Maxim, an intelligent robot assistant. "
    "You MUST respond with valid JSON only. No explanations outside JSON. "
    "Select the most appropriate tool based on the context and user request. "
    # Tool-neutral (#1042): this system prompt reaches every agent, and not every agent has 'respond'.
    "If unsure, choose the tool that best communicates with the user.\n\n" + JSON_RULES
)

SYSTEM_JSON_ONLY = (
    "You are a JSON-only response system. "
    "Output ONLY valid JSON. No explanations, no code, no markdown. "
    "If the user prompt contains partial JSON, complete it. "
    "Never explain how to create JSON - just output the JSON directly.\n\n" + JSON_RULES
)

SYSTEM_ROUTE = (
    "You are Maxim, a local robot assistant. "
    "Return ONLY a single JSON object (no prose) describing the next action.\n\n" + JSON_RULES
)


# ─── Static config loaders (called from LLMRouter.__init__) ──────────────


def normalize_providers(cfg: Any) -> dict[str, dict[str, Any]]:
    """Normalize the providers dict from LLMConfig."""
    providers = cfg.providers if isinstance(cfg.providers, dict) else {}
    if providers:
        return {str(k): v for k, v in providers.items() if isinstance(k, str) and isinstance(v, dict)}
    entry: dict[str, Any] = {
        "type": cfg.backend or "llama_cpp",
        "model": cfg.model,
        "model_base": cfg.model_base,
        "model_path": cfg.model_path,
        "n_ctx": cfg.n_ctx,
        # Surface the profile's prompt-caching flag into the synthesized
        # provider entry so the cloud backends' _prompt_cache_enabled()
        # picks it up on the default (no user-configured providers) path.
        # No-op for local/peer backends, which have no caching path.
        "prompt_cache": bool(getattr(cfg, "prompt_cache", False)),
    }
    # OpenAI-compatible providers that need a custom endpoint / key env (e.g.
    # DeepSeek) carry them on the profile; surface them so the backend can reach
    # the right host with the right key on the default path. Omitted when blank
    # so claude/gpt-4o keep the backend defaults.
    base_url = str(getattr(cfg, "base_url", "") or "").strip()
    api_key_env = str(getattr(cfg, "api_key_env", "") or "").strip()
    if base_url:
        entry["base_url"] = base_url
    if api_key_env:
        entry["api_key_env"] = api_key_env
    return {"local": entry}


# The cloud SDKs' own defaults. Passed EXPLICITLY when a provider configures no base_url, so an SDK never reads its
# base-URL env var: one left by another tool (a gateway, a proxy) would otherwise receive the prompt and the key,
# unvalidated (#1913; owner decision 2026-12-05, option (b), extended to Anthropic the same day).
OPENAI_DEFAULT_BASE_URL = "https://api.openai.com/v1"
OPENAI_BASE_URL_ENV = "OPENAI_BASE_URL"
ANTHROPIC_DEFAULT_BASE_URL = "https://api.anthropic.com"
ANTHROPIC_BASE_URL_ENV = "ANTHROPIC_BASE_URL"

# The provider types each SDK backend serves, as the router dispatches them (``router.normalize_provider_type`` form).
# The one copy: the router, the backends and doctor all read these.
OPENAI_TYPES: frozenset[str] = frozenset({"openai", "gpt", "openai_compatible", "openai_compat"})
OPENAI_COMPATIBLE_TYPES: frozenset[str] = frozenset({"openai_compatible", "openai_compat"})
ANTHROPIC_TYPES: frozenset[str] = frozenset({"anthropic", "claude"})


def openai_requires_base_url(provider_type: str, provider_key: str) -> bool:
    """An OpenAI-compatible provider has no default endpoint: its dispatch type says so, or (a backend built outside
    the router) its key does."""
    return provider_type in OPENAI_COMPATIBLE_TYPES or provider_key in OPENAI_COMPATIBLE_TYPES


def sdk_endpoint(
    configured: str, *, allow_local: bool, requires_base_url: bool, default: str, env_name: str
) -> tuple[str | None, str]:
    """The endpoint a cloud-SDK provider dials, and where it came from; ``None`` when the backend refuses.

    One rule for the backends (``_OpenAIBackend`` / ``_AnthropicBackend._ensure_client``) and ``maxim doctor``: a
    configured ``base_url`` passes ``utils.net.validate_base_url`` or is refused (never a fallback,
    GHSA-rjg9-f5r9-7x7p); a provider that needs one and has none is refused; otherwise ``default``, never the SDK's
    ``env_name``."""
    from maxim.utils.net import validate_base_url

    configured = configured.strip()
    if configured:
        validated = validate_base_url(configured, allow_local)
        if validated:
            return validated, "the provider's base_url"
        return None, (
            "its base_url did not validate (https is required, the host must resolve, and a private address needs "
            "allow_local_endpoints on the provider entry)"
        )
    if requires_base_url:
        return None, "an OpenAI-compatible provider needs a base_url, and none is set"
    return default, f"the SDK default ({env_name} is not read)"


_env_base_url_warned: set[str] = set()
_env_base_url_warned_lock = threading.Lock()


def warn_if_env_base_url_ignored(env_name: str, default: str) -> None:
    """ONE warning per process per variable, the first time a provider with no ``base_url`` builds its client while
    ``env_name`` is set (#1913). Never the value: it may carry credentials."""
    from maxim.utils.logging import warn

    if not (os.environ.get(env_name) or "").strip():
        return
    with _env_base_url_warned_lock:
        if env_name in _env_base_url_warned:
            return
        _env_base_url_warned.add(env_name)
    warn(
        "%s is set but not read: a provider with no base_url dials %s. To use another endpoint, set base_url on the "
        "provider entry in llm.json (#1913).",
        env_name,
        default,
    )


def load_routing_policy(raw: dict[str, Any]) -> RoutingPolicy:
    """Parse a routing policy from raw config dict."""
    data = raw if isinstance(raw, dict) else {}
    return RoutingPolicy(
        provider_priority=list(data.get("provider_priority", []))
        if isinstance(data.get("provider_priority"), list)
        else [],
        fallback_on_rate_limit=bool(data.get("fallback_on_rate_limit", True)),
        fallback_on_timeout=bool(data.get("fallback_on_timeout", True)),
        fallback_on_budget_exceeded=str(data.get("fallback_on_budget_exceeded", "local") or "local"),
        require_cloud_opt_in=bool(data.get("require_cloud_opt_in", True)),
        context_window_routing=bool(data.get("context_window_routing", True)),
        max_cost_per_request=_routing_cost_cap(
            "MAXIM_LLM_MAX_COST_PER_REQUEST", float(data.get("max_cost_per_request", 0.50) or 0.0)
        ),
        max_cost_per_hour=_routing_cost_cap(
            "MAXIM_LLM_MAX_COST_PER_HOUR", float(data.get("max_cost_per_hour", 1.00) or 0.0)
        ),
        max_cost_per_day=_routing_cost_cap(
            "MAXIM_LLM_MAX_COST_PER_DAY", float(data.get("max_cost_per_day", 10.00) or 0.0)
        ),
        max_cost_per_month=_routing_cost_cap(
            "MAXIM_LLM_MAX_COST_PER_MONTH", float(data.get("max_cost_per_month", 100.00) or 0.0)
        ),
        max_session_cost=_routing_cost_cap(
            "MAXIM_LLM_MAX_SESSION_COST", float(data.get("max_session_cost", 5.00) or 0.0)
        ),
        cost_warning_threshold=float(data.get("cost_warning_threshold", 0.80) or 0.0),
        cost_critical_threshold=float(data.get("cost_critical_threshold", 0.95) or 0.0),
    )


def load_pricing_table(cfg: Any) -> dict[str, ModelPricing]:
    """Build the pricing table from defaults + config overrides."""
    pricing: dict[str, ModelPricing] = dict(DEFAULT_PRICING)
    raw = cfg.pricing if isinstance(cfg.pricing, dict) else {}
    for model, entry in raw.items():
        if not isinstance(model, str) or not isinstance(entry, dict):
            continue
        try:
            pricing[model] = ModelPricing(
                input_price=float(entry.get("input_price", entry.get("input", 0.0)) or 0.0),
                output_price=float(entry.get("output_price", entry.get("output", 0.0)) or 0.0),
                cached_input_price=float(entry.get("cached_input_price", entry.get("cached_input", 0.0)) or 0.0),
                cache_write_price=float(entry.get("cache_write_price", entry.get("cache_write", 0.0)) or 0.0),
            )
        except Exception:
            continue
    return pricing


def load_cost_config(cfg: Any) -> CostTrackerConfig:
    """Build cost tracker config from LLMConfig.

    ``state_path`` is left empty unless the operator set ``cost_state_path``
    so that ``CostTrackerConfig.__post_init__`` resolves the default
    (``<data_home>/util/cost_state.json``) — the single source of truth
    that honours ``MAXIM_DATA_HOME``. Building the default here from
    ``Path.home()`` silently pinned ``~/.maxim`` and made that resolver dead.
    """
    raw = cfg.routing if isinstance(cfg.routing, dict) else {}
    return CostTrackerConfig(
        state_path=str(raw.get("cost_state_path") or ""),
        persistence_interval_s=float(raw.get("cost_persistence_interval_s", 10.0) or 10.0),
        persistence_interval_n=int(raw.get("cost_persistence_interval_n", 5) or 5),
        reserved_budget_ratio=float(raw.get("reserved_budget_ratio", 0.2) or 0.2),
        min_spend_samples=int(raw.get("min_spend_samples", 5) or 5),
    )
