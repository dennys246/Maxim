"""#2097: a prompt style Maxim doesn't know is refused by name. It used to get the Mistral format without a warning."""

from __future__ import annotations

import dataclasses
import json
import logging
import os
from pathlib import Path

import pytest

from maxim.exceptions import CONFIG_REFUSALS, PromptStyleUnknown
from maxim.models.language.config import _BUILTIN_PROFILES, LLMConfig, load_llm_config
from maxim.models.language.llama_backend import _LlamaCppBackend
from maxim.models.language.prompt_formats import _build_prompt, list_prompt_styles
from maxim.models.language.profile_loader import _VALID_PROMPT_STYLES
from maxim.models.language.router import LLMRouter
from maxim.runtime.lane_models import require_valid_llm_routing
from tests._child_env import maxim_overrides


@pytest.fixture
def llm_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    for name in maxim_overrides(os.environ):  # a runtime test may have exported some
        monkeypatch.delenv(name)
    path = tmp_path / "llm.json"
    path.write_text("{}", encoding="utf-8")
    monkeypatch.setenv("MAXIM_LLM_CONFIG", str(path))
    return lambda payload: path.write_text(json.dumps(payload), encoding="utf-8")


@pytest.mark.parametrize("style", ["llama3", "", None])
def test_an_unknown_style_is_never_prompted_as_mistral(style) -> None:
    with pytest.raises(PromptStyleUnknown) as refused:
        _build_prompt(LLMConfig(prompt_style=style), "S", "U")
    assert all(name in str(refused.value) for name in list_prompt_styles())


def test_a_spelling_variant_still_works() -> None:
    assert _build_prompt(LLMConfig(prompt_style=" Llama3-Instruct "), "S", "U") == _build_prompt(
        LLMConfig(prompt_style="llama3_instruct"), "S", "U"
    )


def test_every_style_we_ship_is_known(llm_json) -> None:
    import maxim

    local = {n: p for n, p in _BUILTIN_PROFILES.items() if p.get("backend", "llama_cpp") in ("llama_cpp", "pytorch")}
    assert local and all(p.get("prompt_style") in list_prompt_styles() for p in local.values())
    named = {p["prompt_style"] for p in _BUILTIN_PROFILES.values() if p.get("prompt_style")}
    assert named | _VALID_PROMPT_STYLES <= set(list_prompt_styles())
    template = Path(maxim.__file__).parent / "_data" / "templates" / "llm.json"
    llm_json(json.loads(template.read_text(encoding="utf-8")))
    require_valid_llm_routing()


def test_the_env_var_is_refused_at_run_start(llm_json, monkeypatch) -> None:
    monkeypatch.setenv("MAXIM_LLM_PROMPT_STYLE", "llama3")
    with pytest.raises(PromptStyleUnknown, match="MAXIM_LLM_PROMPT_STYLE: 'llama3'.*llama3_instruct"):
        require_valid_llm_routing()


@pytest.mark.parametrize(
    ("payload", "names"),
    [
        ({"prompt_style": "llama3"}, "llm.json prompt_style"),
        ({"profiles": {"mine": {"prompt_style": "llama3"}}}, "profiles.mine.prompt_style"),
        ({"providers": {"local": {"prompt_style": "llama3"}}}, "providers.local.prompt_style"),
    ],
)
def test_each_llm_json_setting_is_refused_by_name(llm_json, payload, names) -> None:
    llm_json(payload)
    with pytest.raises(PromptStyleUnknown, match=names):
        require_valid_llm_routing()


def test_known_and_blank_settings_are_accepted(llm_json, monkeypatch) -> None:
    monkeypatch.setenv("MAXIM_LLM_PROMPT_STYLE", "  ")
    llm_json({"prompt_style": "chatml", "profiles": {"mine": {"prompt_style": None}}, "providers": {"x": {}}})
    assert require_valid_llm_routing() == ({}, {})


@pytest.mark.parametrize(
    "payload", [{"profiles": [1]}, {"providers": "x"}, {"profiles": {"a": "b", "c": None}}, {"providers": {"a": 1}}]
)
def test_a_section_of_another_shape_is_not_a_prompt_style_error(llm_json, payload) -> None:
    llm_json(payload)
    require_valid_llm_routing()


def _profile(style: str) -> str:
    return next(n for n, p in _BUILTIN_PROFILES.items() if p.get("prompt_style") == style and p.get("model_base"))


def test_the_env_var_wins_then_the_profile_entry_then_the_root(llm_json, monkeypatch) -> None:
    name = _profile("chatml")
    assert load_llm_config(profile_override=name).prompt_style == "chatml"
    llm_json({"prompt_style": "gemma"})
    assert load_llm_config(profile_override=name).prompt_style == "gemma"
    llm_json({"prompt_style": "gemma", "profiles": {name: {"prompt_style": "phi3"}}})
    assert load_llm_config(profile_override=name).prompt_style == "phi3"
    monkeypatch.setenv("MAXIM_LLM_PROMPT_STYLE", "mistral")
    assert load_llm_config(profile_override=name).prompt_style == "mistral"


@pytest.mark.parametrize("blank", ["", "  "])
@pytest.mark.parametrize("field", ["prompt_style", "model", "model_base", "model_path", "quantization"])
def test_a_blank_setting_keeps_the_profiles_own_value(llm_json, monkeypatch, field, blank) -> None:
    name, env = _profile("chatml"), f"MAXIM_LLM_{field.upper()}"
    monkeypatch.delenv(env, raising=False)
    own = load_llm_config(profile_override=name)
    monkeypatch.setenv(env, blank)
    assert load_llm_config(profile_override=name) == own
    monkeypatch.delenv(env)
    for value in (blank, None, False):
        llm_json({"profiles": {name: {field: value}}, field: value})
        assert load_llm_config(profile_override=name) == own


def test_an_unknown_quantization_warns_once(llm_json, monkeypatch, caplog) -> None:
    monkeypatch.setattr("maxim.models.language.config._warned_quantizations", set())
    monkeypatch.setenv("MAXIM_LLM_QUANTIZATION", "q99")
    with caplog.at_level(logging.WARNING):
        for _ in range(2):
            assert load_llm_config(profile_override=_profile("chatml")).quantization == "Q4_K_M"
    assert sum("Unknown quantization 'q99'" in r.getMessage() for r in caplog.records) == 1


class _Backend:
    requires_prompt_formatting = True
    supports_model_override = False

    def __init__(self, cfg: LLMConfig) -> None:
        self.cfg, self.prompts = cfg, []

    def complete(self, prompt: str, **_kw) -> str:
        self.prompts.append(prompt)
        return "text"


def _two_provider_router(first_style: str) -> tuple[LLMRouter, list[_Backend]]:
    providers = {"a": {"type": "llama_cpp", "prompt_style": first_style}, "b": {"type": "llama_cpp"}}
    router = LLMRouter(dataclasses.replace(LLMConfig(), enabled=True, prompt_style="chatml", providers=providers))
    backends = [_Backend(router._build_provider_config(p)) for p in providers.values()]
    router._backends.update(zip(providers, backends, strict=True))
    return router, backends


def test_a_call_with_an_unknown_style_raises_and_never_tries_the_next_provider() -> None:
    router, (first, second) = _two_provider_router("llama3")
    with pytest.raises(PromptStyleUnknown):
        router.generate("hi")
    assert first.prompts == second.prompts == []


def test_a_blank_provider_setting_uses_the_sessions_own() -> None:
    router, (first, _second) = _two_provider_router("  ")
    assert router.generate("hi") == "text"
    assert "<|im_start|>" in first.prompts[0]
    fields = ("model", "model_base", "model_path", "prompt_style")
    for blank in ("  ", "", None):
        built = router._build_provider_config({"type": "llama_cpp", **dict.fromkeys(fields, blank)})
        assert [getattr(built, f) for f in fields] == [getattr(router.cfg, f) for f in fields]


@pytest.fixture
def style_warnings(monkeypatch, caplog):
    monkeypatch.setattr("maxim.models.language.prompt_formats._warned_models", set())
    caplog.set_level(logging.WARNING)

    def build(cfg: LLMConfig) -> list[str]:
        """What a router finds with no style of its own when it builds each of its backends (no model is loaded): a
        transformers model is warned about, and a llama.cpp one carries the mark that makes its file decide."""
        caplog.clear()
        router = LLMRouter(dataclasses.replace(cfg, enabled=True))
        backends = [router._get_backend_for_provider(key) for key in router._providers]
        said = [r.getMessage() for r in caplog.records if "No prompt_style is set" in r.getMessage()]
        marked = [b.cfg for b in backends if isinstance(b, _LlamaCppBackend) and b.cfg.prompt_style_omitted]
        assert not any(c.model_path in line for c in marked for line in said)  # never told it uses the default
        return said + [f"{c.model_path} has no style, only {c.prompt_style!r} by default" for c in marked]

    return build


def test_a_transformers_model_with_no_style_is_warned_about_once(llm_json, style_warnings) -> None:
    llm_json({"profiles": {"mine": {"backend": "pytorch", "model_base": "Org/A"}}})
    cfg = load_llm_config(profile_override="mine")
    (said,) = style_warnings(cfg)
    assert "Org/A" in said and "'mistral_instruct'" in said and "chatml" in said
    assert style_warnings(cfg) == []


def test_a_model_file_with_no_style_is_marked_for_its_backend(llm_json, style_warnings) -> None:
    llm_json({"profiles": {"mine": {"model_path": "/m/mine.gguf"}}})
    (said,) = style_warnings(load_llm_config(profile_override="mine"))
    assert "/m/mine.gguf" in said


def test_a_provider_with_its_own_file_and_no_style_is_marked_for_its_backend(llm_json, style_warnings) -> None:
    llm_json({"providers": {"own": {"type": "llama_cpp", "model_path": "/m/own.gguf"}}})
    (said,) = style_warnings(load_llm_config(profile_override=_profile("chatml")))
    assert "/m/own.gguf" in said and "'chatml'" in said


@pytest.mark.parametrize(
    ("payload", "profile"),
    [
        ({}, None),
        ({}, "no-such-profile"),
        ({"profiles": {"mine": {"model_path": "/m/a.gguf", "prompt_style": "chatml"}}}, "mine"),
        ({"prompt_style": "chatml", "profiles": {"mine": {"model_path": "/m/a.gguf"}}}, "mine"),
        ({"providers": {"p": {"type": "llama_cpp", "model_path": "/m/a.gguf", "prompt_style": "phi"}}}, None),
        (
            {
                "profiles": {"mine": {"model_path": "/m/a.gguf"}},
                "providers": {"s": {"type": "maxim_peer", "base_url": "http://127.0.0.1:1/v1", "model": "m"}},
            },
            "mine",
        ),
    ],
    ids=["default", "typo", "own-style", "root-style", "provider-style", "served"],
)
def test_no_style_warning_when_the_format_is_right_or_unused(llm_json, style_warnings, payload, profile) -> None:
    llm_json(payload)
    assert style_warnings(load_llm_config(profile_override=profile)) == []


def test_the_warning_is_about_the_model_the_backend_loads(llm_json, style_warnings, monkeypatch, tmp_path) -> None:
    """llama.cpp loads model_path, transformers model_base: comparing or naming the other one is a false warning."""
    session = load_llm_config(profile_override=_profile("chatml"))
    session = dataclasses.replace(session, model_path=str(tmp_path / "sess.gguf"))
    monkeypatch.chdir(tmp_path)

    def said(**providers) -> list[str]:
        return style_warnings(dataclasses.replace(session, providers=providers))

    assert said(p={"type": "llama_cpp", "model_base": "other"}) == []
    assert said(p={"type": "llama_cpp", "model_path": "sess.gguf"}) == []
    assert said(p={"type": "pytorch", "model_path": "/m/unused.gguf"}) == []
    assert said(p={"type": "pytorch", "model_base": LLMConfig().model_base, "prompt_style": "mistral_instruct"}) == []
    (default_model,) = said(p={"type": "pytorch", "model_base": LLMConfig().model_base})  # in the session's chatml
    assert "'chatml'" in default_model
    (by_backend_key,) = said(p={"backend": "pytorch", "model_base": "Org/C"})
    assert "model Org/C," in by_backend_key
    first, second = said(a={"type": "pytorch", "model_base": "Org/A"}, b={"type": "pytorch", "model_base": "Org/B"})
    assert "model Org/A," in first and "model Org/B," in second


def test_the_same_file_through_home_or_a_link_is_the_same_model(
    llm_json, style_warnings, monkeypatch, tmp_path
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "blob").touch()
    (tmp_path / "m.gguf").symlink_to(tmp_path / "blob")
    session = load_llm_config(profile_override=_profile("chatml"))
    session = dataclasses.replace(session, model_path=str(tmp_path / "m.gguf"))
    provider = {"type": "llama_cpp", "model_path": "~/m.gguf"}
    assert style_warnings(dataclasses.replace(session, providers={"p": provider})) == []
    (said,) = style_warnings(dataclasses.replace(session, prompt_style="mistral_instruct", prompt_style_omitted=True))
    assert "m.gguf" in said and "blob" not in said  # named as configured, not by the link's target


def test_the_model_base_is_named_when_there_is_no_file() -> None:
    from maxim.models.language.router import _model_loaded

    assert _model_loaded(LLMConfig(model_base="mine", model_path=""), "llama_cpp") == "mine"


def test_a_transformers_profile_with_only_a_file_runs_the_default_model_unwarned(llm_json, style_warnings) -> None:
    llm_json({"profiles": {"mine": {"backend": "pytorch", "model_path": "/m/unread.gguf"}}})
    assert style_warnings(load_llm_config(profile_override="mine")) == []


def test_a_transformers_fallback_runs_its_own_model(llm_json) -> None:
    """The placement entry left out model_base, so the fallback ran the session's model."""
    from maxim.runtime.lane_backends import _placement_entry_to_provider
    from maxim.runtime.worker_pool import Origin, ProviderPlacement

    llm_json({"profiles": {"mine": {"backend": "pytorch", "model_base": "Org/A", "prompt_style": "chatml"}}})
    entry, _cloud = _placement_entry_to_provider(ProviderPlacement(origin=Origin.LOCAL, model="mine"), "fallback-1")
    session = load_llm_config(profile_override=_profile("chatml"))
    router = LLMRouter(dataclasses.replace(session, enabled=True, providers={"fallback-1": entry}))
    assert router._get_backend_for_provider("fallback-1")._get_model_id() == "Org/A"


@pytest.mark.parametrize("name", [n for n, p in _BUILTIN_PROFILES.items() if not p.get("cloud")])
def test_a_fallback_runs_as_its_own_profile_does(llm_json, name) -> None:
    """Every field that says which model runs and how it is prompted, so one left out later fails here."""
    from maxim.runtime.lane_backends import _placement_entry_to_provider
    from maxim.runtime.worker_pool import Origin, ProviderPlacement

    session = load_llm_config(profile_override=_profile("chatml"))
    entry, _cloud = _placement_entry_to_provider(ProviderPlacement(origin=Origin.LOCAL, model=name), "fallback-1")
    built = LLMRouter(dataclasses.replace(session, enabled=True))._build_provider_config(entry)
    sessions = {"max_tokens", "temperature", "top_p", "top_k", "repeat_penalty", "n_gpu_layers", "n_threads", "seed"}
    own, got = (dataclasses.asdict(c) for c in (load_llm_config(profile_override=name), built))
    assert {k: got[k] for k in own if k not in sessions | {"enabled"}} == {
        k: v for k, v in own.items() if k not in sessions | {"enabled"}
    }


def test_a_users_provider_entry_cannot_rename_the_model_asked_for() -> None:
    router, _backends = _two_provider_router("chatml")
    built = router._build_provider_config({"type": "llama_cpp", "profile": "other", "quantization": "Q8_0"})
    assert (built.profile, built.quantization) == (router.cfg.profile, router.cfg.quantization)


@pytest.mark.parametrize("blank", ["", "  "])
def test_a_blank_number_or_stop_keeps_the_profiles_own(llm_json, monkeypatch, blank) -> None:
    name = _profile("llama3_instruct")
    own = load_llm_config(profile_override=name)
    assert own.n_ctx != LLMConfig().n_ctx and own.stop != LLMConfig().stop
    keys = (
        "n_ctx",
        "max_tokens",
        "temperature",
        "top_p",
        "top_k",
        "repeat_penalty",
        "n_gpu_layers",
        "seed",
        "n_threads",
    )
    for value in (blank, None):
        llm_json({"profiles": {name: dict.fromkeys((*keys, "stop"), value)}})
        assert load_llm_config(profile_override=name) == own
    llm_json({})
    for key in keys:
        monkeypatch.setenv(f"MAXIM_LLM_{key.upper()}", blank)
    assert load_llm_config(profile_override=name) == own
    monkeypatch.setenv("MAXIM_LLM_N_GPU_LAYERS", "0")
    monkeypatch.setenv("MAXIM_LLM_N_CTX", "many")
    chosen = load_llm_config(profile_override=name)
    assert (chosen.n_gpu_layers, chosen.n_ctx) == (
        0,
        LLMConfig().n_ctx,
    )  # 0 is a choice; a word still gives the default


@pytest.mark.parametrize("own_base", [None, "Qwen2.5-14B-Instruct"], ids=["file-only", "base-on-disk"])
def test_a_fallback_whose_file_is_missing_loads_nothing_else(llm_json, monkeypatch, tmp_path, own_base) -> None:
    """The gate is asked for the fallback's own model. It used to be asked for the session's, which is on disk, and then
    another model than the pinned one was loaded."""
    from types import SimpleNamespace

    from maxim.runtime.lane_backends import _placement_entry_to_provider
    from maxim.runtime.worker_pool import Origin, ProviderPlacement

    mine = {"model_path": str(tmp_path / "gone.gguf"), "prompt_style": "chatml"}
    llm_json({"profiles": {"mine": mine | ({"model_base": own_base} if own_base else {})}})
    on_disk = tmp_path / "other.gguf"
    on_disk.touch()
    asked, loaded = [], []
    monkeypatch.setattr("maxim.models.language.config.build_model_path", lambda *_a, **_k: str(on_disk))
    monkeypatch.setattr(
        "maxim.models.download.ensure_available", lambda name, **_k: asked.append(name) or name == _profile("chatml")
    )
    monkeypatch.setattr(
        "maxim.models.language.llama_backend.require_optional_dependency",
        lambda *_a, **_k: SimpleNamespace(Llama=lambda **kw: loaded.append(kw)),
    )
    entry, _cloud = _placement_entry_to_provider(ProviderPlacement(origin=Origin.LOCAL, model="mine"), "fallback-1")
    session = load_llm_config(profile_override=_profile("chatml"))
    router = LLMRouter(dataclasses.replace(session, enabled=True, providers={"fallback-1": entry}))
    assert router._get_backend_for_provider("fallback-1").warmup() is False
    assert asked == ["mine"] and loaded == []


def test_a_style_chosen_later_ends_the_warning(llm_json, style_warnings) -> None:
    llm_json({"profiles": {"mine": {"model_path": "/m/mine.gguf"}}})
    cfg = load_llm_config(profile_override="mine")
    assert style_warnings(dataclasses.replace(cfg, prompt_style="chatml")) == []


def test_an_llm_agent_with_an_unknown_profile_lets_the_file_decide(llm_json) -> None:
    from maxim.agents.llm_agent import LLMAgent

    assert not LLMAgent(profile=_profile("chatml"))._get_llm_config().prompt_style_omitted
    assert LLMAgent(profile="mine", model_path="/m/mine.gguf")._get_llm_config().prompt_style_omitted


def test_a_fallback_placement_keeps_the_omission(llm_json, style_warnings) -> None:
    from maxim.runtime.lane_backends import _placement_entry_to_provider
    from maxim.runtime.worker_pool import Origin, ProviderPlacement

    llm_json({"profiles": {"mine": {"model_path": "/m/mine.gguf"}}})
    placement = ProviderPlacement(origin=Origin.LOCAL, model="mine")
    provider, is_cloud = _placement_entry_to_provider(placement, "fallback-1")
    assert not is_cloud
    session = load_llm_config(profile_override=_profile("chatml"))
    (said,) = style_warnings(dataclasses.replace(session, providers={"fallback-1": provider}))
    assert "/m/mine.gguf" in said and "'mistral_instruct'" in said


def test_a_router_built_outside_a_lane_manager_is_refused_too(monkeypatch) -> None:
    from maxim.models.download import LLM_DISABLED, consented_router

    monkeypatch.setenv("MAXIM_LLM_PROMPT_STYLE", "llama3")
    with pytest.raises(PromptStyleUnknown):
        consented_router(dataclasses.replace(LLMConfig(), enabled=True), interactive=False)
    assert consented_router(dataclasses.replace(LLMConfig(), enabled=False), interactive=False) == (None, LLM_DISABLED)


def test_every_start_path_refuses_and_doctor_reports(llm_json, monkeypatch) -> None:
    from maxim.cli import _require_valid_model_config
    from maxim.doctor.checks import check_llm_routing
    from maxim.runtime.lane_backends import build_primary_router

    monkeypatch.setenv("MAXIM_LLM_PROMPT_STYLE", "llama3")
    for start in (_require_valid_model_config, build_primary_router):
        with pytest.raises(PromptStyleUnknown):
            start()
    row = check_llm_routing()
    assert row.status == "fail" and "llama3_instruct" in row.message
    assert issubclass(PromptStyleUnknown, CONFIG_REFUSALS)  # the CLI exits 2
