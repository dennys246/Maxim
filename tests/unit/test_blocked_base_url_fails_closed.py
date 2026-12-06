"""A blocked base_url is a refusal, whatever the provider is called (private advisory, fixed in 1.3.5).

``cloud_dispatch.sdk_endpoint`` (``_OpenAIBackend._get_base_url`` before #1913) returns None when ``validate_base_url`` refuses the configured URL (for example a
loopback endpoint without ``allow_local_endpoints``). ``_ensure_client`` used to refuse a missing base_url only when
the provider's KEY was ``openai_compatible``/``openai_compat``, while the router dispatches on the provider's TYPE.
So a provider keyed ``local`` of type ``openai`` built a client with ``base_url=None``, and the OpenAI SDK fell back to
``OPENAI_BASE_URL`` or api.openai.com: a configuration meant to stay local sent its prompt to a cloud endpoint.

These tests build the real backend against a stub SDK and assert whether a client is constructed, and with what URL.
"""

from __future__ import annotations

import re
import types
from typing import Any
from urllib.parse import urlparse

import pytest

from maxim.models.language.cloud_dispatch import OPENAI_DEFAULT_BASE_URL
from maxim.models.language.config import LLMConfig
from maxim.models.language.openai_backend import _OpenAIBackend

LOOPBACK = "http://127.0.0.1:8080/v1"


@pytest.fixture
def built(monkeypatch) -> list[dict[str, Any]]:
    """Every OpenAI(...) construction's kwargs, with the SDK and the address-checked client stubbed out."""
    calls: list[dict[str, Any]] = []

    class _FakeOpenAI:
        def __init__(self, **kwargs: Any) -> None:
            calls.append(kwargs)

    from maxim.models.language import openai_backend
    from maxim.utils import http

    monkeypatch.setattr(
        openai_backend, "require_optional_dependency", lambda *a, **k: types.SimpleNamespace(OpenAI=_FakeOpenAI)
    )
    monkeypatch.setattr(http, "address_checked_client", lambda *a, **k: None)
    monkeypatch.setenv("TEST_PROVIDER_KEY", "sk-test")
    return calls


def _hosts(text: str) -> list[str]:
    """The hostnames of the URLs in a doctor row, in order: a host is compared parsed and whole, never as a
    substring (CodeQL py/incomplete-url-substring-sanitization)."""
    return [urlparse(url).hostname or "" for url in re.findall(r"https?://[^\s,;)]+", text)]


def _backend(provider_key: str, entry: dict[str, Any], **top: Any) -> _OpenAIBackend:
    cfg = LLMConfig(providers={provider_key: {"api_key_env": "TEST_PROVIDER_KEY", **entry}}, **top)
    return _OpenAIBackend(cfg, provider_key=provider_key)


@pytest.mark.parametrize(
    "provider_key, provider_type",
    [("local", "openai"), ("my-llama", "openai_compatible"), ("openai", "openai"), ("openai_compatible", "openai")],
)
def test_a_blocked_base_url_builds_no_client_whatever_the_provider_is_called(built, provider_key, provider_type):
    backend = _backend(provider_key, {"type": provider_type, "base_url": LOOPBACK})
    assert backend._ensure_client() is None
    assert built == []  # never constructed with base_url=None, so the SDK default is never reached


def test_a_blocked_profile_base_url_builds_no_client(built, monkeypatch):
    """The profile's own provider (router-synthesized, so no entry in the backend's cfg.providers) is refused too."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    backend = _OpenAIBackend(LLMConfig(backend="openai", base_url=LOOPBACK), provider_key="local")
    assert backend._ensure_client() is None and built == []


def test_an_openai_compatible_type_without_a_base_url_builds_no_client(built):
    """Through the router, the shipped path: it builds this backend with its own dispatch type."""
    cfg = LLMConfig(
        enabled=True,
        cloud_enabled=True,
        providers={"my-llama": {"type": "openai_compatible", "api_key_env": "TEST_PROVIDER_KEY"}},
    )
    backend = _routed(cfg, "my-llama")
    assert backend is not None and backend._ensure_client() is None and built == []


def test_a_permitted_loopback_endpoint_is_used(built):
    backend = _backend("local", {"type": "openai", "base_url": LOOPBACK, "allow_local_endpoints": True})
    assert backend._ensure_client() is not None
    assert [c["base_url"] for c in built] == [LOOPBACK]


def test_openai_with_no_base_url_configured_still_uses_the_sdk_default(built):
    """Nothing was configured, so nothing was blocked: the real OpenAI provider keeps its default endpoint, passed
    explicitly so the SDK never reads OPENAI_BASE_URL (#1913)."""
    backend = _backend("openai", {"type": "openai"})
    assert backend._ensure_client() is not None
    assert [c["base_url"] for c in built] == [OPENAI_DEFAULT_BASE_URL]


def test_openai_base_url_in_the_env_is_never_dialled_and_warns_once(built, monkeypatch, caplog):
    """#1913, owner decision (b): an OPENAI_BASE_URL left by another tool never receives the prompt or the key."""
    import logging

    from maxim.models.language import cloud_dispatch

    monkeypatch.setenv("OPENAI_BASE_URL", "https://stray.example/v1")
    monkeypatch.setattr(cloud_dispatch, "_env_base_url_warned", set())
    with caplog.at_level(logging.WARNING):
        for _ in range(2):
            assert _backend("openai", {"type": "openai"})._ensure_client() is not None
    assert [c["base_url"] for c in built] == [OPENAI_DEFAULT_BASE_URL] * 2
    warned = [r.getMessage() for r in caplog.records if "OPENAI_BASE_URL is set but not read" in r.getMessage()]
    assert len(warned) == 1 and "stray.example" not in warned[0], warned


def test_no_warning_when_openai_base_url_is_unset_or_a_base_url_is_configured(built, monkeypatch, caplog):
    import logging

    from maxim.models.language import cloud_dispatch
    from maxim.utils import net

    monkeypatch.setattr(cloud_dispatch, "_env_base_url_warned", set())
    monkeypatch.setattr(net, "validate_base_url", lambda url, allow_local: url)  # DNS-free: the client IS built
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    with caplog.at_level(logging.WARNING):
        assert _backend("openai", {"type": "openai"})._ensure_client() is not None
        monkeypatch.setenv("OPENAI_BASE_URL", "https://stray.example/v1")
        assert (
            _backend("ds", {"type": "openai", "base_url": "https://api.deepseek.com/v1"})._ensure_client() is not None
        )
    assert len(built) == 2, "a client must be built, or the no-warning assertion tests nothing"
    assert not [r for r in caplog.records if "OPENAI_BASE_URL" in r.getMessage()]


# ── maxim doctor shows the endpoint by the backend's own rule (#1913) ───────────────────────────────────────


def _doctor_rows(monkeypatch, cfg: LLMConfig):
    from maxim.doctor import checks
    from maxim.models.language import config as llm_config
    from maxim.utils import net

    # DNS-free: the suite's network guard blocks resolution; loopback stays refused unless allowed, as for real
    monkeypatch.setattr(
        net, "validate_base_url", lambda url, allow_local: url if allow_local or "127.0.0.1" not in url else None
    )
    monkeypatch.setattr(llm_config, "load_llm_config", lambda *a, **k: cfg)
    return {r.name: r for r in checks.check_cloud_endpoints()}


def test_doctor_shows_each_openai_providers_endpoint_and_its_source(monkeypatch):
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    cfg = LLMConfig(
        providers={
            "openai": {"type": "openai"},
            "ds": {"type": "openai_compatible", "base_url": "https://api.deepseek.com/v1"},
            "local": {"type": "openai", "base_url": LOOPBACK},
            "bare": {"type": "openai_compatible"},
            "llama": {"type": "llama_cpp"},
        }
    )
    rows = _doctor_rows(monkeypatch, cfg)
    assert set(rows) == {f"OpenAI endpoint ({k})" for k in ("openai", "ds", "local", "bare")}
    assert rows["OpenAI endpoint (openai)"].status == "ok"
    assert _hosts(rows["OpenAI endpoint (openai)"].message) == ["api.openai.com"]
    assert rows["OpenAI endpoint (ds)"].status == "ok" and "provider's base_url" in rows["OpenAI endpoint (ds)"].message
    assert (
        rows["OpenAI endpoint (local)"].status == "warn"
        and "did not validate" in rows["OpenAI endpoint (local)"].message
    )
    assert (
        rows["OpenAI endpoint (bare)"].status == "warn" and "needs a base_url" in rows["OpenAI endpoint (bare)"].message
    )


def test_doctor_names_an_ignored_openai_base_url_without_its_value(monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "https://user:secret@stray.example/v1")
    rows = _doctor_rows(monkeypatch, LLMConfig(providers={"openai": {"type": "openai"}}))
    row = rows["OpenAI endpoint (openai)"]
    assert row.status == "warn" and "OPENAI_BASE_URL is set and ignored" in row.message
    assert "stray.example" not in row.message + (row.fix or "")


def test_doctor_and_backend_agree_on_every_shape(built, monkeypatch):
    """The row and the call cannot drift: for each shape the backend builds a client exactly when doctor shows an
    endpoint, and with that endpoint."""
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    entries = {
        "openai": {"type": "openai"},
        "ds": {"type": "openai_compatible", "base_url": "https://api.deepseek.com/v1"},
        "local": {"type": "openai", "base_url": LOOPBACK},
        "ok-local": {"type": "openai", "base_url": LOOPBACK, "allow_local_endpoints": True},
        "bare": {"type": "openai_compatible"},
    }
    for key, entry in entries.items():
        built.clear()
        cfg = LLMConfig(
            enabled=True, cloud_enabled=True, providers={key: {"api_key_env": "TEST_PROVIDER_KEY", **entry}}
        )
        row = _doctor_rows(monkeypatch, cfg)[f"OpenAI endpoint ({key})"]
        backend = _routed(cfg, key)
        client = backend._ensure_client()
        assert (client is not None) == (row.status == "ok"), key
        if client is not None:
            assert built[0]["base_url"].startswith(row.message.split(" ")[0].rstrip("/")), (key, row.message)


def test_a_provider_keyed_openai_compatible_needs_a_base_url_in_doctor_too(built, monkeypatch):
    """The key-name half of requires_base_url (a backend keyed openai_compatible whose type is plain openai)."""
    cfg = LLMConfig(providers={"openai_compatible": {"type": "openai", "api_key_env": "TEST_PROVIDER_KEY"}})
    row = _doctor_rows(monkeypatch, cfg)["OpenAI endpoint (openai_compatible)"]
    assert row.status == "warn" and "needs a base_url" in row.message
    assert _OpenAIBackend(cfg, provider_key="openai_compatible")._ensure_client() is None and built == []


def test_maxim_doctor_runs_the_cloud_endpoint_rows(monkeypatch):
    """The caller: run_all_checks puts the rows in its Environment section (what `maxim doctor` and /api/diagnose
    show)."""
    from maxim.doctor import checks

    monkeypatch.setattr(checks, "check_cloud_endpoints", lambda: [checks.CheckResult("OpenAI endpoint (x)", "ok", "m")])
    source = __import__("inspect").getsource(checks.run_all_checks)
    assert "*check_cloud_endpoints()" in source


def test_doctor_reports_an_unloadable_llm_json_instead_of_raising(monkeypatch):
    from maxim.doctor import checks
    from maxim.models.language import config as llm_config

    def _boom(*a, **k):
        raise ValueError("bad json")

    monkeypatch.setattr(llm_config, "load_llm_config", _boom)
    [row] = checks.check_cloud_endpoints()
    assert row.status == "warn" and "did not load" in row.message


# ── Anthropic: the same rule (#1913, owner 2026-12-05) ───────────────────────────────────────────────────────


@pytest.fixture
def anthropic_built(monkeypatch) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    class _FakeAnthropic:
        def __init__(self, **kwargs: Any) -> None:
            calls.append(kwargs)

    from maxim.models.language import anthropic_backend, cloud_dispatch
    from maxim.utils import http, net

    monkeypatch.setattr(
        anthropic_backend,
        "require_optional_dependency",
        lambda *a, **k: types.SimpleNamespace(Anthropic=_FakeAnthropic),
    )
    monkeypatch.setattr(http, "address_checked_client", lambda *a, **k: None)
    monkeypatch.setattr(
        net, "validate_base_url", lambda url, allow_local: url if allow_local or "127.0.0.1" not in url else None
    )
    monkeypatch.setattr(cloud_dispatch, "_env_base_url_warned", set())
    monkeypatch.setenv("TEST_PROVIDER_KEY", "k-test")
    return calls


def _anthropic(entry: dict[str, Any]):
    from maxim.models.language.anthropic_backend import _AnthropicBackend

    cfg = LLMConfig(providers={"claude": {"type": "anthropic", "api_key_env": "TEST_PROVIDER_KEY", **entry}})
    return _AnthropicBackend(cfg, provider_key="claude")


def test_anthropic_with_no_base_url_dials_the_default_and_ignores_the_env(anthropic_built, monkeypatch, caplog):
    import logging

    from maxim.models.language.cloud_dispatch import ANTHROPIC_DEFAULT_BASE_URL

    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://gateway.example")
    with caplog.at_level(logging.WARNING):
        for _ in range(2):
            assert _anthropic({})._ensure_client() is not None
    assert [c["base_url"] for c in anthropic_built] == [ANTHROPIC_DEFAULT_BASE_URL] * 2
    warned = [r.getMessage() for r in caplog.records if "ANTHROPIC_BASE_URL is set but not read" in r.getMessage()]
    assert len(warned) == 1 and "gateway.example" not in warned[0]


def test_anthropic_uses_a_configured_base_url_and_refuses_a_blocked_one(anthropic_built):
    assert _anthropic({"base_url": "https://gw.example/anthropic"})._ensure_client() is not None
    assert anthropic_built[-1]["base_url"] == "https://gw.example/anthropic"
    anthropic_built.clear()
    assert _anthropic({"base_url": LOOPBACK})._ensure_client() is None and anthropic_built == []


def test_doctor_shows_the_anthropic_endpoint(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://gateway.example")
    rows = _doctor_rows(monkeypatch, LLMConfig(providers={"claude": {"type": "anthropic"}}))
    row = rows["Anthropic endpoint (claude)"]
    assert (
        row.status == "warn"
        and _hosts(row.message) == ["api.anthropic.com"]
        and "ANTHROPIC_BASE_URL is set and ignored" in row.message
    )


def test_a_gpt_typed_provider_is_a_cloud_provider():
    """`gpt` dispatches to the OpenAI backend, so the cloud gate applies to it (the router's type sets, #1913)."""
    from maxim.models.language.router import LLMRouter

    router = LLMRouter(LLMConfig(providers={"g": {"type": "gpt"}}))
    assert router._provider_is_cloud({"type": "gpt"})


# ── the router's dispatch type decides, not the entry's raw "type" field ─────────────────────────────────────


def _routed(cfg: LLMConfig, provider_key: str):
    from maxim.models.language.router import LLMRouter

    router = LLMRouter(cfg)
    return router._get_backend_for_provider(provider_key)


@pytest.mark.parametrize(
    "providers, top",
    [
        ({"ds": {"type": "OpenAI-Compatible", "api_key_env": "TEST_PROVIDER_KEY"}}, {}),
        ({"ds": {"backend": "openai_compatible", "api_key_env": "TEST_PROVIDER_KEY"}}, {}),
        ({"ds": {"api_key_env": "TEST_PROVIDER_KEY"}}, {"backend": "openai_compatible"}),
    ],
)
def test_an_openai_compatible_dispatch_without_a_base_url_builds_no_client(built, providers, top):
    backend = _routed(LLMConfig(enabled=True, cloud_enabled=True, providers=providers, **top), "ds")
    assert backend is not None and backend._ensure_client() is None
    assert built == []


def test_the_default_openai_compatible_profile_without_a_base_url_builds_no_client(built, monkeypatch):
    """The default path: no providers; the router synthesizes the profile's provider under the key "local"."""
    cfg = LLMConfig(enabled=True, cloud_enabled=True, backend="openai_compatible", api_key_env="TEST_PROVIDER_KEY")
    from maxim.models.language.router import LLMRouter

    router = LLMRouter(cfg)
    key = next(iter(router._providers))
    backend = router._get_backend_for_provider(key)
    assert backend is not None and backend._ensure_client() is None
    assert built == []


# ── an explicit provider entry uses only its own endpoint and key, never the profile's ──────────────────────


def test_an_explicit_openai_entry_beside_a_local_profile_keeps_its_default_endpoint(built, monkeypatch):
    """The profile's base_url belongs to the profile's provider; a separate OpenAI entry is not refused for it."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai")
    cfg = LLMConfig(base_url=LOOPBACK, providers={"openai": {"type": "openai"}})
    assert _OpenAIBackend(cfg, provider_key="openai")._ensure_client() is not None
    assert built == [{**built[0], "api_key": "sk-openai", "base_url": OPENAI_DEFAULT_BASE_URL}]


def test_an_explicit_entry_never_sends_its_key_to_the_profiles_endpoint_or_the_profiles_key_to_its_own(
    built, monkeypatch
):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-deepseek")
    cfg = LLMConfig(
        base_url="https://api.deepseek.com/v1", api_key_env="DEEPSEEK_API_KEY", providers={"openai": {"type": "openai"}}
    )
    assert _OpenAIBackend(cfg, provider_key="openai")._ensure_client() is not None
    assert (built[0]["api_key"], built[0]["base_url"]) == ("sk-openai", OPENAI_DEFAULT_BASE_URL)


# ── the lane builders give the entries they synthesize their own endpoint ───────────────────────────────────


def test_a_cloud_profile_fallback_placement_carries_its_profiles_endpoint():
    from maxim.runtime.lane_backends import _placement_entry_to_provider
    from maxim.runtime.worker_pool import Origin, ProviderPlacement

    prov, is_cloud = _placement_entry_to_provider(ProviderPlacement(origin=Origin.CLOUD, model="gemini-2.5-flash"), "k")
    assert is_cloud and prov["base_url"] == "https://generativelanguage.googleapis.com/v1beta/openai/"
    assert prov["api_key_env"] == "GOOGLE_API_KEY"


def test_the_cloud_fallback_flag_carries_its_profiles_endpoint_and_keeps_the_primarys(monkeypatch):
    from maxim.runtime.lane_backends import LaneBackendManager

    monkeypatch.setenv("MAXIM_CLOUD_FALLBACK_MODEL", "deepseek-chat")
    primary = LLMConfig(backend="openai_compatible", base_url="https://example.org/v1", api_key_env="TEST_PROVIDER_KEY")
    lane = types.SimpleNamespace(name="large")
    out = LaneBackendManager._maybe_inject_cloud_fallback(object.__new__(LaneBackendManager), lane, primary)
    assert out.providers["cloud-fallback"]["base_url"] == "https://api.deepseek.com/v1"
    assert out.providers["local"]["base_url"] == "https://example.org/v1"
    assert out.providers["local"]["api_key_env"] == "TEST_PROVIDER_KEY"


def test_a_placement_tail_keeps_the_primarys_endpoint():
    from maxim.runtime.lane_backends import _inject_placement_tail
    from maxim.runtime.worker_pool import Origin, ProviderPlacement

    primary = LLMConfig(backend="openai_compatible", base_url="https://example.org/v1", api_key_env="TEST_PROVIDER_KEY")
    out = _inject_placement_tail(
        primary, (ProviderPlacement(origin=Origin.CLOUD, model="gemini-2.5-flash"),), lane_name="large", logger=None
    )
    assert out.providers["primary"]["base_url"] == "https://example.org/v1"
    assert out.providers["primary"]["api_key_env"] == "TEST_PROVIDER_KEY"


# ── the Anthropic backend follows the same rule for its key ─────────────────────────────────────────────────


def test_an_explicit_anthropic_entry_never_takes_the_profiles_key(monkeypatch):
    from maxim.models.language.anthropic_backend import _AnthropicBackend

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-deepseek")
    cfg = LLMConfig(
        api_key_env="DEEPSEEK_API_KEY", api_key="sk-deepseek-config", providers={"claude": {"type": "anthropic"}}
    )
    assert _AnthropicBackend(cfg, provider_key="claude")._get_api_key() == ""


def test_the_anthropic_profiles_own_provider_keeps_the_profiles_key(monkeypatch):
    from maxim.models.language.anthropic_backend import _AnthropicBackend

    monkeypatch.setenv("CLAUDE_KEY_ENV", "sk-claude")
    cfg = LLMConfig(backend="anthropic", api_key_env="CLAUDE_KEY_ENV")
    assert _AnthropicBackend(cfg, provider_key="local")._get_api_key() == "sk-claude"


def test_a_placement_tails_anthropic_fallback_never_gets_the_primarys_key(monkeypatch):
    """The lane path: a DeepSeek primary with its key on LLMConfig.api_key, then a Claude fallback with no key."""
    from maxim.models.language.anthropic_backend import _AnthropicBackend
    from maxim.runtime.lane_backends import _inject_placement_tail
    from maxim.runtime.worker_pool import Origin, ProviderPlacement

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    primary = LLMConfig(backend="openai", base_url="https://api.deepseek.com/v1", api_key="sk-deepseek-placement")
    out = _inject_placement_tail(
        primary, (ProviderPlacement(origin=Origin.CLOUD, model="claude-sonnet"),), lane_name="large", logger=None
    )
    fallback = next(k for k in out.providers if k != "primary")
    assert _AnthropicBackend(out, provider_key=fallback)._get_api_key() == ""
    assert out.providers["primary"]["api_key"] == "sk-deepseek-placement"
