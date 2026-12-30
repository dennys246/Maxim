"""#2097: a prompt style Maxim doesn't know is refused by name. It used to get the Mistral format without a warning."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from maxim.exceptions import CONFIG_REFUSALS, PromptStyleUnknown
from maxim.models.language.config import _BUILTIN_PROFILES, LLMConfig, load_llm_config
from maxim.models.language.prompt_formats import _build_prompt, list_prompt_styles
from maxim.runtime.lane_models import require_valid_llm_routing


@pytest.fixture
def llm_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("MAXIM_LLM_PROMPT_STYLE", raising=False)
    path = tmp_path / "llm.json"
    path.write_text("{}", encoding="utf-8")
    monkeypatch.setenv("MAXIM_LLM_CONFIG", str(path))
    return lambda payload: path.write_text(json.dumps(payload), encoding="utf-8")


@pytest.mark.parametrize("style", ["llama3", "", None])
def test_a_prompt_is_never_built_in_a_guessed_format(style) -> None:
    with pytest.raises(PromptStyleUnknown) as refused:
        _build_prompt(LLMConfig(prompt_style=style), "S", "U")
    assert all(name in str(refused.value) for name in list_prompt_styles())


def test_a_spelling_variant_still_works() -> None:
    assert _build_prompt(LLMConfig(prompt_style=" Llama3-Instruct "), "S", "U") == _build_prompt(
        LLMConfig(prompt_style="llama3_instruct"), "S", "U"
    )


def test_every_shipped_profile_names_a_known_style() -> None:
    styles = {name: p["prompt_style"] for name, p in _BUILTIN_PROFILES.items() if "prompt_style" in p}
    assert styles and set(styles.values()) <= set(list_prompt_styles())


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


def test_a_blank_env_var_keeps_the_profiles_own_style(llm_json, monkeypatch) -> None:
    monkeypatch.setenv("MAXIM_LLM_PROMPT_STYLE", "")
    qwen = next(n for n, p in _BUILTIN_PROFILES.items() if p.get("prompt_style") == "chatml" and "qwen" in n)
    assert load_llm_config(profile_override=qwen).prompt_style == "chatml"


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
    assert issubclass(PromptStyleUnknown, CONFIG_REFUSALS)  # the CLI exits 2; no broad handler runs without the LLM
