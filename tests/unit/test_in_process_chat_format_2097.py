"""#2097: a model in this process is prompted in its file's own chat format, and a right profile keeps its prompt.

The model files are header-only GGUFs, the templates are rendered by llama-cpp-python's own formatter, and only the
model itself is a fake.
"""

from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

from maxim.exceptions import CONFIG_REFUSALS, ChatFormatRefused, PromptStyleUnknown
from maxim.models.language.config import LLMConfig
from maxim.models.language.file_chat_format import _STYLE_MARKERS, FileTemplate
from maxim.models.language.llama_backend import _LlamaCppBackend
from maxim.models.language.prompt_formats import _build_prompt, list_prompt_styles
from maxim.models.language.router import LLMRouter
from tests.unit.test_server_chat_format_2071 import (
    CHATML_FILE,
    DEEPSEEK,
    GEMMA,
    LLAMA2,
    LLAMA3,
    MISTRAL,
    PHI3,
    PHI3_AS_USER,
    write_gguf,
)

FILES = {
    "chatml": CHATML_FILE,
    "im_start": CHATML_FILE,
    "llama3_instruct": LLAMA3,
    "llama2_chat": LLAMA2,
    "mistral_instruct": MISTRAL,
    "gemma": GEMMA,
    "phi3": PHI3,
}
PHI4 = (
    "{% for m in messages %}{{ '<|im_start|>' + m['role'] + '<|im_sep|>' + m['content'] + '<|im_end|>' }}{% endfor %}"
)
BOS_ID = 1


class _Llama:
    """llama-cpp-python's surface the backend uses. Its vocabulary has one special token, "<s>", and like the real one
    it puts a start token before a text prompt (when the vocabulary asks) and never before a prompt given as tokens."""

    adds_bos = True

    def __init__(self, **kwargs) -> None:
        self.kwargs, self.sent = kwargs, []

    def token_bos(self) -> int:
        return BOS_ID

    def tokenize(self, text: bytes, add_bos: bool = True, special: bool = False) -> list[int]:
        head, *rest = text.decode().split("<s>") if special else [text.decode()]
        ids = [ord(c) + 1000 for c in head]
        for part in rest:
            ids += [BOS_ID, *(ord(c) + 1000 for c in part)]
        return [BOS_ID] * (add_bos and self.adds_bos) + ids

    def __call__(self, prompt, **kwargs):
        tokens = prompt if isinstance(prompt, list) else self.tokenize(prompt.encode(), special=True)
        self.sent.append(SimpleNamespace(prompt=prompt, tokens=tokens, stop=kwargs["stop"]))
        return {"choices": [{"text": "reply"}]}


def text_of(sent) -> str:
    """What the model is shown, start tokens included."""
    return "".join("<s>" if t == BOS_ID else chr(t - 1000) for t in sent.tokens)


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    pytest.importorskip("llama_cpp.llama_chat_format")
    monkeypatch.delenv("MAXIM_LLM_PROMPT_STYLE", raising=False)
    monkeypatch.setattr(
        "maxim.models.language.llama_backend.require_optional_dependency",
        lambda *_a, **_k: SimpleNamespace(Llama=_Llama),
    )


def backend_for(path: Path, style: str = "mistral_instruct", **cfg) -> _LlamaCppBackend:
    return _LlamaCppBackend(LLMConfig(model_path=str(path), prompt_style=style, **cfg))


def ask(backend: _LlamaCppBackend, system: str = "SYS", user: str = "USR", stop: tuple[str, ...] = ("</s>",)):
    assert backend.complete_chat(system, user, max_tokens=8, temperature=0.0, stop=stop) == "reply"
    return backend._llm.sent[-1]


def test_every_style_with_a_marker_has_a_file_here() -> None:
    assert set(FILES) == set(_STYLE_MARKERS) <= set(list_prompt_styles())


@pytest.mark.parametrize("style", sorted(FILES))
def test_a_right_profile_keeps_todays_prompt_and_stop_words(tmp_path, caplog, style) -> None:
    backend = backend_for(write_gguf(tmp_path / "m.gguf", FILES[style]), style)
    with caplog.at_level(logging.WARNING):
        sent = ask(backend, stop=("one", "two"))
    today = _build_prompt(backend.cfg, "SYS", "USR")
    assert text_of(sent) == "<s>" + today.removeprefix("<s>")  # a start token of its own is the one change
    if not today.startswith("<s>"):
        assert sent.prompt == today  # sent as the same text, byte for byte
    assert sent.stop == ["one", "two"]
    assert (backend.prompt_format.name, backend.prompt_format.source) == (style, "profile")
    assert caplog.text == ""


@pytest.mark.parametrize("style", sorted(FILES))
def test_a_template_counts_as_its_own_style_only(style) -> None:
    same = {s for s in list_prompt_styles() if FileTemplate(FILES[style], "", "").is_style(s)}
    assert same == ({"chatml", "im_start"} if style in ("chatml", "im_start") else {style})


def test_phi4_is_not_chatml() -> None:
    assert not FileTemplate(PHI4, "", "").is_style("chatml")


def test_a_wrong_profile_loses_to_the_file_with_a_warning(tmp_path, caplog) -> None:
    """``maxim model add`` guesses chatml from "qwen" in DeepSeek-R1-Distill-Qwen's name."""
    backend = backend_for(write_gguf(tmp_path / "r1-qwen.gguf", DEEPSEEK), "chatml")
    sent = ask(backend, stop=("<|im_end|>",))
    assert text_of(sent) == "<s>SYS<User>USR<Assistant>"
    assert sent.stop == ["<|im_end|>", "</s>"]  # the file's end token, or the reply runs on
    assert backend.prompt_format.source == "model_file"
    assert "r1-qwen.gguf" in caplog.text and "'chatml'" in caplog.text and "using the file's" in caplog.text


@pytest.mark.parametrize("style", ["phi", "alpaca", "vicuna"])
def test_a_style_with_no_marker_gives_way_to_a_file_with_a_template(tmp_path, style) -> None:
    backend = backend_for(write_gguf(tmp_path / "m.gguf", CHATML_FILE), style)
    assert text_of(ask(backend)) == "<s><|im_start|>system\nSYS<|im_end|>\n<|im_start|>user\nUSR<|im_end|>\n" + (
        "<|im_start|>assistant\n"
    )


@pytest.mark.parametrize(
    ("template", "expected"),
    [
        (MISTRAL, "<s>[INST] SYS\n\nUSR [/INST]"),
        (GEMMA, "<s><start_of_turn>user\nSYS\n\nUSR<end_of_turn>\n<start_of_turn>model\n"),
        (PHI3, "<s><|user|>\nSYS\n\nUSR<|end|>\n<|assistant|>\n"),
        (PHI3_AS_USER, "<s><|user|>\nSYS\n\nUSR<|end|>\n<|assistant|>\n"),
    ],
    ids=["mistral", "gemma", "drops-it", "answers-it"],
)
def test_a_template_that_takes_no_system_message_gets_it_in_the_user_text(tmp_path, template, expected) -> None:
    backend = backend_for(write_gguf(tmp_path / "m.gguf", template), "alpaca")
    assert text_of(ask(backend)) == expected
    assert backend.prompt_format.source == "model_file_folded"
    assert backend.prompt_format.name.startswith("chat_template.folded:")


@pytest.mark.parametrize("template", [DEEPSEEK, MISTRAL])
def test_a_blank_system_text_is_left_out(tmp_path, template) -> None:
    shown = text_of(ask(backend_for(write_gguf(tmp_path / "m.gguf", template), "alpaca"), system="  ", user=" USR "))
    assert shown in ("<s><User>USR<Assistant>", "<s>[INST] USR [/INST]")


def test_with_no_style_set_the_file_decides_without_a_warning(tmp_path, caplog) -> None:
    backend = backend_for(write_gguf(tmp_path / "m.gguf", LLAMA3), prompt_style_omitted=True)
    assert "<|start_header_id|>" in text_of(ask(backend))
    assert backend.prompt_format.source == "model_file"
    mistral = backend_for(write_gguf(tmp_path / "x.gguf", MISTRAL), prompt_style_omitted=True)
    ask(mistral)
    assert mistral.prompt_format.source == "model_file_folded"  # not "profile": no profile said so
    assert caplog.text == ""


def _damaged(path: Path) -> Path:
    path.write_bytes(b"GGUF\x03")
    return path


@pytest.mark.parametrize(
    ("make", "says"),
    [
        (lambda p: write_gguf(p, None), "no chat template"),
        (lambda p: write_gguf(p, "  \n"), "no chat template"),
        (_damaged, "can't be read"),
    ],
    ids=["none", "blank", "damaged"],
)
def test_no_template(tmp_path, caplog, make, says) -> None:
    path = make(tmp_path / "m.gguf")
    styled = backend_for(path, "vicuna")
    assert text_of(ask(styled)) == "<s>" + _build_prompt(styled.cfg, "SYS", "USR")
    assert styled.prompt_format.source == "profile"
    assert says in caplog.text and "'vicuna'" in caplog.text

    unset = backend_for(path, prompt_style_omitted=True)
    with pytest.raises(ChatFormatRefused, match=says) as refused:
        unset.complete_chat("SYS", "USR", max_tokens=8, temperature=0.0, stop=())
    assert unset._llm is None  # refused before the load
    assert "llama3_instruct" in str(refused.value) and "MAXIM_LLM_PROMPT_STYLE" in refused.value.fix_hint
    assert str(tmp_path) not in str(refused.value)


@pytest.mark.parametrize(
    ("template", "says"),
    [("{% if %}", "does not compile"), ("{{ messages[0]['role'] }}", "can't carry a system message")],
)
def test_a_template_that_cannot_be_used_is_refused_by_name(tmp_path, template, says) -> None:
    with pytest.raises(ChatFormatRefused, match=f"m.gguf.*{says}"):
        backend_for(write_gguf(tmp_path / "m.gguf", template), "chatml").warmup()


def test_a_style_set_by_hand_wins_with_a_warning(tmp_path, monkeypatch, caplog) -> None:
    monkeypatch.setenv("MAXIM_LLM_PROMPT_STYLE", " ChatML ")
    path = write_gguf(tmp_path / "m.gguf", DEEPSEEK)
    backend = backend_for(path, "chatml")
    assert "<|im_start|>" in text_of(ask(backend))
    assert backend.prompt_format.source == "profile" and "as asked" in caplog.text
    other = backend_for(path, "gemma")  # a style that came from somewhere else
    ask(other)
    assert other.prompt_format.source == "model_file"
    unset = backend_for(path, "chatml", prompt_style_omitted=True)
    ask(unset)
    assert unset.prompt_format.source == "model_file"


def test_a_start_token_is_never_doubled_and_never_lost(tmp_path, monkeypatch) -> None:
    path = write_gguf(tmp_path / "m.gguf", LLAMA2)
    assert ask(backend_for(path, "llama2_chat")).tokens[:2] == [BOS_ID, ord("[") + 1000]
    monkeypatch.setattr(_Llama, "adds_bos", False)
    alone = ask(backend_for(path, "llama2_chat"))
    assert alone.tokens[:2] == [BOS_ID, ord("[") + 1000] and isinstance(alone.prompt, str)


def test_an_end_token_the_vocabulary_adds_is_kept(tmp_path, monkeypatch) -> None:
    plain = _Llama.tokenize

    def with_end(self, text, add_bos=True, special=False):
        return plain(self, text, add_bos, special) + [7] * add_bos

    monkeypatch.setattr(_Llama, "tokenize", with_end)
    sent = ask(backend_for(write_gguf(tmp_path / "m.gguf", LLAMA2), "llama2_chat"))
    assert sent.tokens[:2] == [BOS_ID, ord("[") + 1000] and sent.tokens[-1] == 7


def test_a_file_that_arrives_by_download_is_read(tmp_path, monkeypatch) -> None:
    path = tmp_path / "late.gguf"
    monkeypatch.setattr(
        "maxim.models.download.ensure_available", lambda *_a, **_k: bool(write_gguf(path, DEEPSEEK)) or True
    )
    backend = backend_for(path, "chatml")
    assert backend.prompt_format is None
    assert text_of(ask(backend)) == "<s>SYS<User>USR<Assistant>"


def _router(path: Path, **cfg) -> LLMRouter:
    provider = {"type": "llama_cpp", "model_path": str(path)}
    return LLMRouter(LLMConfig(enabled=True, providers={"p": provider, "q": provider}, **cfg))


def test_the_router_sends_and_reports_the_format_really_used(tmp_path) -> None:
    from maxim.models.language import call_accounting as CA

    router = _router(write_gguf(tmp_path / "m.gguf", DEEPSEEK), prompt_style="chatml")
    before = CA.snapshot()
    assert router._complete_text("SYS", "USR", temperature=0.3, max_tokens=8)[0] == "reply"
    window, _ = CA.delta(before, CA.snapshot())
    (key,) = window[router.call_serial]["entries"]
    entry = CA.entry_dict(key, 1)
    assert (entry["chat_format"], entry["chat_format_source"]) == ("chat_template.default", "model_file")
    used = router._backends[entry["provider_key"]]
    assert text_of(used._llm.sent[-1]) == "<s>SYS<User>USR<Assistant>"


def test_a_backend_that_never_loaded_reports_no_format(tmp_path) -> None:
    served = _router(tmp_path / "m.gguf")._served_call_for("p", "m", backend_for(tmp_path / "m.gguf"), 0.1)
    assert (served.chat_format, served.chat_format_source) == (None, "unknown")


def test_a_refusal_ends_the_call_and_never_tries_the_next_provider(tmp_path, monkeypatch) -> None:
    router = _router(write_gguf(tmp_path / "m.gguf", None), prompt_style_omitted=True)
    built: list[str] = []
    real = router._get_backend_for_provider
    monkeypatch.setattr(router, "_get_backend_for_provider", lambda key: built.append(key) or real(key))
    with pytest.raises(ChatFormatRefused):
        router.generate("USR", system="SYS")
    assert len(set(built)) == 1
    assert issubclass(ChatFormatRefused, PromptStyleUnknown) and issubclass(ChatFormatRefused, CONFIG_REFUSALS)


@pytest.mark.parametrize("kind", ["LLMAgent", "ChatLLMAgent"])
def test_an_llm_agent_follows_the_file_and_reports_a_refusal(tmp_path, kind) -> None:
    from maxim.agents import llm_agent

    agent_class = getattr(llm_agent, kind)
    agent = agent_class(profile="mine", model_path=str(write_gguf(tmp_path / "m.gguf", DEEPSEEK)))
    assert agent.generate("USR", system_prompt="SYS") == "reply"
    assert text_of(agent._backend._llm.sent[-1]) == "<s>SYS<User>USR<Assistant>"
    bare = agent_class(profile="mine", model_path=str(write_gguf(tmp_path / "bare.gguf", None)))
    with pytest.raises(ChatFormatRefused):
        bare.generate("USR")
