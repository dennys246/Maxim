"""#2106: the in-process Hugging Face backend, end to end but for the libraries, which the CI suite does not install.

``torch`` and ``transformers`` are small fakes: numpy arrays for tensors, a one-character-per-token tokenizer, and a
model that writes a scripted reply and asks the stopping criteria after each token, as ``generate`` does.
``test_hf_backend_real_libraries_2106.py`` runs the same backend on a tiny random model where they are installed.
"""

from __future__ import annotations

import contextlib
import re
import sys
import threading
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

import maxim.models.language
from maxim.exceptions import ChatFormatRefused, PromptStyleUnknown
from maxim.models.language import call_accounting
from maxim.models.language.config import LLMConfig
from maxim.models.language.llama_backend import _LlamaCppBackend
from maxim.models.language.prompt_formats import _build_prompt
from maxim.models.language.router import LLMRouter, _picks_its_format
from maxim.models.language.transformers_backend import _own_window, _PyTorchTransformersBackend
from maxim.models.language.types import BackendContextOverflow
from maxim.utils.optional_deps import OptionalDependencyError
from tests.unit.test_server_chat_format_2071 import CHATML_FILE, DEEPSEEK, GEMMA, LLAMA2, LLAMA3, MISTRAL, PHI3

SPECIALS = ("<s>", "</s>", "<|im_start|>", "<|im_end|>")
TEMPLATES = {
    "chatml": CHATML_FILE,
    "llama3_instruct": LLAMA3,
    "llama2_chat": LLAMA2,
    "mistral_instruct": MISTRAL,
    "gemma": GEMMA,
    "phi3": PHI3,
}
CHATML_PROMPT = "<|im_start|>system\nSYS<|im_end|>\n<|im_start|>user\nUSR<|im_end|>\n<|im_start|>assistant\n"


class _Tokenizer:
    """One id per special token or character. ``adds_bos`` is a tokenizer that puts "<s>" before every text."""

    bos_token, bos_token_id, eos_token, eos_token_id = "<s>", 0, "</s>", 1

    def __init__(self, chat_template: str | dict | None = CHATML_FILE, adds_bos: bool = False) -> None:
        self.chat_template, self.adds_bos = chat_template, adds_bos

    def apply_chat_template(self, messages, *, chat_template, tokenize, add_generation_prompt) -> str:
        """Rendered as ``transformers`` renders it."""
        from jinja2.sandbox import ImmutableSandboxedEnvironment

        assert tokenize is False and add_generation_prompt is True
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        env.globals["raise_exception"] = _refuse
        return env.from_string(chat_template).render(
            messages=messages, add_generation_prompt=True, bos_token=self.bos_token, eos_token=self.eos_token
        )

    def __call__(self, text, *, return_tensors=None, add_special_tokens=True, truncation=False, max_length=None):
        parts = re.findall("|".join(map(re.escape, SPECIALS)) + "|.", text, re.S)
        ids = [SPECIALS.index(p) if p in SPECIALS else ord(p) + 100 for p in parts]
        ids = [0] * (add_special_tokens and self.adds_bos) + ids
        ids = ids[:max_length] if truncation else ids
        return {"input_ids": np.array([ids]), "attention_mask": np.ones((1, len(ids)), dtype=int)}

    def decode(self, ids, skip_special_tokens=False) -> str:
        texts = (SPECIALS[i] if i < 100 else chr(i - 100) for i in ids)
        return "".join(t for t in texts if not (skip_special_tokens and t in SPECIALS))


def _refuse(message: str) -> None:
    raise ValueError(message)


class _Model:
    def __init__(self, tokenizer: _Tokenizer, reply: str) -> None:
        self.reply = tokenizer(reply, add_special_tokens=False)["input_ids"][0].tolist()
        self.seen: list[int] | None = None
        self.mask_len = self.written = 0
        self.config = SimpleNamespace(max_position_embeddings=None)

    def generate(self, *, input_ids, attention_mask, max_new_tokens, stopping_criteria=(), **_kw):
        self.seen, self.mask_len, ids = input_ids[0].tolist(), attention_mask.shape[1], input_ids
        for self.written, token in enumerate(self.reply[:max_new_tokens], start=1):
            ids = np.append(ids, [[token]], axis=1)
            if any(criterion(ids, None) for criterion in stopping_criteria):
                break
        return ids


@pytest.fixture(autouse=True)
def libraries(monkeypatch):
    """The two libraries, and what ``from_pretrained`` finds: set ``tokenizer`` and ``reply`` before the first call."""
    found = SimpleNamespace(tokenizer=_Tokenizer(), reply="reply", model=None, loads=0, window=None)

    def load_model(*_a, **_k) -> _Model:
        found.loads += 1
        found.model = _Model(found.tokenizer, found.reply)
        found.model.config.max_position_embeddings = found.window
        return found.model

    torch, transformers = ModuleType("torch"), ModuleType("transformers")
    torch.cuda = SimpleNamespace(is_available=lambda: False)
    torch.float32, torch.no_grad = "float32", contextlib.nullcontext
    transformers.AutoTokenizer = SimpleNamespace(from_pretrained=lambda *_a, **_k: found.tokenizer)
    transformers.AutoModelForCausalLM = SimpleNamespace(from_pretrained=load_model)
    transformers.StoppingCriteria, transformers.StoppingCriteriaList = object, list
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setattr(
        "maxim.models.language.transformers_backend.require_optional_dependency", lambda *_a, **_k: None
    )
    monkeypatch.delenv("MAXIM_LLM_PROMPT_STYLE", raising=False)
    return found


def backend_for(**cfg) -> _PyTorchTransformersBackend:
    return _PyTorchTransformersBackend(LLMConfig(**{"model_base": "Org/A", "prompt_style": "chatml", **cfg}))


def complete(
    backend, prompt: str = CHATML_PROMPT, max_tokens: int = 50, stop: tuple[str, ...] = ("<|im_end|>",)
) -> str:
    return backend.complete(prompt, max_tokens=max_tokens, temperature=0.0, stop=stop)


def test_a_stop_word_in_the_prompt_does_not_end_the_reply(libraries) -> None:
    """The end of a ChatML prompt holds its stop word, so every reply used to end after one token."""
    libraries.reply = "a whole reply"
    assert complete(backend_for()) == "a whole reply"


@pytest.mark.parametrize("stop", ["<|im_end|>", "STOP"])
def test_a_stop_word_in_the_reply_ends_it(libraries, stop) -> None:
    libraries.reply = f"one{stop}two"
    assert complete(backend_for(), stop=("unused", stop)) == "one"
    assert libraries.model.written == len("one") + (1 if stop == "<|im_end|>" else len(stop))  # not only cut off after


def test_a_prompt_that_fills_the_window_is_refused_whole(libraries) -> None:
    """It used to lose its end, the question and the reply's opening, without a word."""
    size = len(libraries.tokenizer(CHATML_PROMPT)["input_ids"][0])
    with pytest.raises(BackendContextOverflow) as refused:
        complete(backend_for(n_ctx=size))
    assert "raise llm.n_ctx" in refused.value.fix_hint
    assert (refused.value.requested_tokens, refused.value.context_window) == (size, size)
    assert libraries.model.seen is None


def test_a_long_prompt_is_sent_whole_with_the_room_that_is_left(libraries) -> None:
    """llama.cpp's rule: the prompt is never cut, the reply gets shorter."""
    size = len(libraries.tokenizer(CHATML_PROMPT)["input_ids"][0])
    assert complete(backend_for(n_ctx=size + 3)) == "rep"
    assert libraries.tokenizer.decode(libraries.model.seen) == CHATML_PROMPT


def test_the_router_reports_a_prompt_that_is_too_long(caplog) -> None:
    provider = {"type": "pytorch", "model_base": "Org/A", "prompt_style": "chatml", "n_ctx": 40}
    router = LLMRouter(LLMConfig(enabled=True, providers={"p": provider}))
    assert router._complete_text("S" * 50, "U", temperature=0.0, max_tokens=8)[0] == ""
    assert "prompt overflows p's context window" in caplog.text
    assert router._provider_states["p"].last_error.startswith("context_overflow")


def ask(backend, system: str = "SYS", user: str = "USR", stop: tuple[str, ...] = ()) -> str:
    return backend.complete_chat(system, user, max_tokens=50, temperature=0.0, stop=stop)


def sent(libraries) -> str:
    """What the model was shown, special tokens included."""
    return libraries.tokenizer.decode(libraries.model.seen)


@pytest.mark.parametrize("adds_bos", [False, True])
@pytest.mark.parametrize("style", sorted(TEMPLATES))
def test_a_right_profile_keeps_todays_prompt(libraries, caplog, style, adds_bos) -> None:
    libraries.tokenizer = _Tokenizer(TEMPLATES[style], adds_bos)
    backend = backend_for(prompt_style=style)
    assert ask(backend) == "reply"
    today = _build_prompt(backend.cfg, "SYS", "USR")
    assert sent(libraries) == "<s>" * adds_bos + (today.removeprefix("<s>") if adds_bos else today)
    assert (backend.prompt_format.name, backend.prompt_format.source) == (style, "profile")
    assert caplog.text == ""


def test_two_start_tokens_become_one_on_the_ids_and_the_mask(libraries) -> None:
    libraries.tokenizer = _Tokenizer(LLAMA2, adds_bos=True)
    ask(backend_for(prompt_style="llama2_chat"))
    assert libraries.model.seen[0] == 0 and libraries.model.seen[1] != 0
    assert libraries.model.mask_len == len(libraries.model.seen)


@pytest.mark.parametrize("template", [DEEPSEEK, LLAMA3, {"default": DEEPSEEK, "tool_use": CHATML_FILE}])
def test_a_wrong_profile_follows_the_tokenizer_and_says_so(libraries, caplog, template) -> None:
    libraries.tokenizer = _Tokenizer(template, adds_bos=True)
    backend = backend_for()
    assert ask(backend) == "reply"
    own = template["default"] if isinstance(template, dict) else template
    messages = [{"role": "system", "content": "SYS"}, {"role": "user", "content": "USR"}]
    rendered = libraries.tokenizer.apply_chat_template(
        messages, chat_template=own, tokenize=False, add_generation_prompt=True
    )
    assert sent(libraries) == rendered and "<|im_start|>" not in rendered  # nothing added around it either
    assert backend.prompt_format.source == "model_file"
    assert caplog.text.count("using the tokenizer's") == 1


def test_a_template_that_writes_no_start_token_gets_none(libraries) -> None:
    """A template writes every special token its model needs, as the ``transformers`` guide says."""
    libraries.tokenizer = _Tokenizer(CHATML_FILE, adds_bos=True)
    ask(backend_for(prompt_style="gemma"))
    assert sent(libraries).startswith("<|im_start|>")


def test_a_template_ends_the_reply_at_its_own_end_token(libraries) -> None:
    libraries.tokenizer, libraries.reply = _Tokenizer(DEEPSEEK), "one</s>two"
    assert ask(backend_for()) == "one"
    assert libraries.model.written == len("one") + 1


def test_a_template_with_no_system_role_gets_it_in_the_user_message(libraries) -> None:
    libraries.tokenizer = _Tokenizer(GEMMA)
    backend = backend_for()
    ask(backend)
    assert backend.prompt_format.source == "model_file_folded"
    assert "SYS\n\nUSR" in sent(libraries)


def test_a_style_set_by_hand_beats_the_tokenizer(libraries, monkeypatch, caplog) -> None:
    monkeypatch.setenv("MAXIM_LLM_PROMPT_STYLE", "chatml")
    libraries.tokenizer = _Tokenizer(LLAMA3)
    ask(backend_for())
    assert sent(libraries) == CHATML_PROMPT and "as asked" in caplog.text


def test_no_template_uses_the_style_that_was_set_with_a_warning(libraries, caplog) -> None:
    libraries.tokenizer = _Tokenizer(None)
    ask(backend_for())
    assert sent(libraries) == CHATML_PROMPT and "has no chat template" in caplog.text


@pytest.mark.parametrize(
    ("template", "omitted", "why"),
    [
        (None, True, "its tokenizer has no chat template"),
        ({"tool_use": CHATML_FILE}, True, "several chat templates and no default"),
        ("{{ raise_exception('never') }}", False, "can't carry a system message"),
        ("{% if %}", False, "can't carry a system message"),
    ],
    ids=["none", "no-default", "refuses", "broken"],
)
def test_no_usable_format_is_refused_before_the_load_each_time(libraries, template, omitted, why) -> None:
    libraries.tokenizer = _Tokenizer(template)
    backend = backend_for(prompt_style_omitted=omitted)
    for _ in range(2):  # the second call used to be an empty reply
        with pytest.raises(ChatFormatRefused, match=why):
            ask(backend)
    assert libraries.loads == 0
    libraries.tokenizer = _Tokenizer(CHATML_FILE)
    backend.unload()
    assert ask(backend) == "reply"  # unload() forgets the refusal


def test_an_unknown_style_is_refused_as_one() -> None:
    with pytest.raises(PromptStyleUnknown, match="not a prompt style"):
        ask(backend_for(prompt_style="llama3"))


def test_a_load_that_fails_is_still_an_empty_reply(libraries, monkeypatch) -> None:
    def fail(*_a, **_k):
        raise OSError("no such model")

    monkeypatch.setattr(sys.modules["transformers"].AutoModelForCausalLM, "from_pretrained", fail)
    backend = backend_for()
    assert (ask(backend), ask(backend), backend.warmup()) == ("", "", False)


def test_a_failed_load_after_unload_does_not_repeat_an_old_refusal(libraries, monkeypatch) -> None:
    libraries.tokenizer = _Tokenizer(None)
    backend = backend_for(prompt_style_omitted=True)
    with pytest.raises(ChatFormatRefused):
        ask(backend)
    backend.unload()
    monkeypatch.setattr(sys.modules["transformers"].AutoTokenizer, "from_pretrained", lambda *_a, **_k: 1 / 0)
    assert (ask(backend), ask(backend)) == ("", "")


def test_a_call_made_during_the_load_waits_for_it(libraries, monkeypatch) -> None:
    """It used to get an empty reply, which the router counted as a failure of the model."""
    loading, go = threading.Event(), threading.Event()
    load = sys.modules["transformers"].AutoModelForCausalLM.from_pretrained

    def slow(*args, **kwargs):
        loading.set()
        assert go.wait(10)
        return load(*args, **kwargs)

    monkeypatch.setattr(sys.modules["transformers"].AutoModelForCausalLM, "from_pretrained", slow)
    backend, replies, waiting = backend_for(), [], threading.Event()
    lock = backend._lock

    class Watched:
        def __enter__(self) -> None:
            if threading.current_thread() is calling:
                waiting.set()
            lock.acquire()

        def __exit__(self, *_exc) -> None:
            lock.release()

    backend._lock = Watched()
    calling = threading.Thread(target=lambda: replies.append(ask(backend)), daemon=True)
    warming = threading.Thread(target=backend.warmup, daemon=True)
    warming.start()
    assert loading.wait(10)
    calling.start()
    assert waiting.wait(10) and replies == []  # it reached the lock the load holds
    go.set()
    warming.join(10)
    calling.join(10)
    assert replies == ["reply"] and libraries.loads == 1


def test_the_model_is_not_offered_before_it_is_on_its_device(libraries, monkeypatch) -> None:
    torch = sys.modules["torch"]
    torch.float16 = "float16"
    torch.cuda = SimpleNamespace(is_available=lambda: True, get_device_name=lambda _i: "gpu")
    backend, offered = backend_for(quantization="F16"), []
    monkeypatch.setattr(_Model, "to", lambda self, _d: offered.append(backend._model) or self, raising=False)
    assert backend.warmup() and offered == [None]


def test_a_missing_package_is_named_on_every_call(monkeypatch) -> None:
    def missing(name, **_k):
        raise OptionalDependencyError(name, extra="llm-torch", feature="x")

    monkeypatch.setattr("maxim.models.language.transformers_backend.require_optional_dependency", missing)
    backend = backend_for()
    for _ in range(2):  # the second call used to be an empty reply
        with pytest.raises(OptionalDependencyError):
            ask(backend)


@pytest.mark.parametrize(("window", "used"), [(20, 20), (None, 4096), (0, 4096), (9999, 4096)])
def test_the_models_own_window_limits_a_larger_n_ctx(libraries, caplog, window, used) -> None:
    libraries.window = window
    backend = backend_for(n_ctx=4096)
    assert backend.warmup() and backend._n_ctx == used
    assert ("Set llm.n_ctx to 20" in caplog.text) == (window == 20)
    if window == 20:
        with pytest.raises(BackendContextOverflow) as refused:
            complete(backend)
        assert "set llm.n_ctx to 20" in refused.value.fix_hint and "raise" not in refused.value.fix_hint


@pytest.mark.parametrize(
    ("rope", "own"),
    [
        (None, 20),
        ({"rope_type": "yarn", "factor": 4.0}, 20),  # already counted in
        ({"rope_type": "linear", "factor": 4.0}, None),
        ({"type": "dynamic", "factor": 4.0}, None),  # the older spelling
        ({"full_attention": {"rope_type": "linear"}, "sliding_attention": {"rope_type": "default"}}, None),
    ],
)
def test_a_length_before_scaling_is_not_the_window(rope, own) -> None:
    text = SimpleNamespace(max_position_embeddings=20, rope_scaling=rope)
    assert _own_window(SimpleNamespace(config=text)) == own
    nested = SimpleNamespace(get_text_config=lambda: text)  # an image model keeps its text settings one level down
    assert _own_window(SimpleNamespace(config=nested)) == own


def test_every_in_process_backend_picks_its_own_format() -> None:
    """The router builds a prompt only for a backend without ``complete_chat``, and then from the profile alone: a
    shipped one on that path is #2106 again."""
    for cls in (_LlamaCppBackend, _PyTorchTransformersBackend):
        assert cls(LLMConfig()).requires_prompt_formatting and _picks_its_format(cls(LLMConfig()))
    language = Path(maxim.models.language.__file__).parent
    asking = {
        p.name for p in language.glob("*.py") if re.search(r"requires_prompt_formatting\b.*= True", p.read_text())
    }
    assert asking == {"llama_backend.py", "transformers_backend.py"}


def _router(**entry) -> LLMRouter:
    provider = {"type": "pytorch", "model_base": "Org/A", **entry}
    return LLMRouter(LLMConfig(enabled=True, prompt_style="chatml", providers={"p": provider}))


def test_a_dispatch_follows_the_tokenizer_and_the_report_names_it(libraries) -> None:
    libraries.tokenizer = _Tokenizer(LLAMA3)
    router = _router()
    before = call_accounting.snapshot()
    assert router._complete_text("SYS", "USR", temperature=0.0, max_tokens=8)[0] == "reply"
    assert "<|start_header_id|>system<|end_header_id|>" in sent(libraries)
    window, _ = call_accounting.delta(before, call_accounting.snapshot())
    (key,) = window[router.call_serial]["entries"]
    entry = call_accounting.entry_dict(key, 1)
    assert (entry["chat_format"], entry["chat_format_source"]) == ("chat_template.default", "model_file")


def test_a_refused_format_reaches_the_call_and_the_run_that_waits(libraries) -> None:
    libraries.tokenizer = _Tokenizer(None)
    with pytest.raises(ChatFormatRefused):
        _router()._complete_text("SYS", "USR", temperature=0.0, max_tokens=8)
    waiting = _router()
    waiting.warmup()
    with pytest.raises(ChatFormatRefused):
        waiting.wait_ready(timeout=10)


def test_a_missing_library_is_not_called_a_bad_template(tmp_path, monkeypatch) -> None:
    """The shared rules compile a template in a ``try``: llama.cpp's missing library must pass through it."""
    from maxim.models.language import file_chat_format
    from tests.unit.test_server_chat_format_2071 import write_gguf

    def missing(*_a, **_k):
        raise OptionalDependencyError("llama_cpp", extra="llm-llama", feature="x")

    monkeypatch.setattr(file_chat_format, "require_optional_dependency", missing)
    with pytest.raises(OptionalDependencyError):
        file_chat_format.resolve_prompt_format(write_gguf(tmp_path / "m.gguf", DEEPSEEK), "chatml", style_omitted=False)
