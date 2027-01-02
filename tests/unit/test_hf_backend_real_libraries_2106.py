"""#2106 with the real ``torch`` and ``transformers``: a tiny random model and a one-character tokenizer, both built
here, so nothing is downloaded. Skipped where the ``llm-torch`` extra is not installed, the CI suite included; the fakes
in ``test_hf_backend_2106.py`` cover the same rules there.
"""

from __future__ import annotations

from importlib.util import find_spec

import pytest

from maxim.models.language.config import LLMConfig
from maxim.models.language.prompt_formats import _build_prompt
from maxim.models.language.transformers_backend import _own_window, _PyTorchTransformersBackend
from maxim.models.language.types import BackendContextOverflow
from tests.unit.test_server_chat_format_2071 import CHATML_FILE, DEEPSEEK, GEMMA, LLAMA2

# The tests skip, not the module: the nightly lanes collect every file and fail on one that skips at import.
pytestmark = pytest.mark.skipif(
    any(find_spec(name) is None for name in ("torch", "transformers", "tokenizers")),
    reason="needs the llm-torch extra",
)

SPECIALS = ["<s>", "</s>", "<|im_start|>", "<|im_end|>"]


def _tokenizer(template: str):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors
    from transformers import PreTrainedTokenizerFast

    characters = [*map(chr, range(32, 127)), "\n", "\uff5c", "\u2581"]
    vocab = {token: i for i, token in enumerate([*SPECIALS, *characters])}
    raw = Tokenizer(models.WordLevel(vocab, unk_token=" "))
    raw.pre_tokenizer, raw.decoder = pre_tokenizers.Split("", "isolated"), decoders.Fuse()
    raw.post_processor = processors.TemplateProcessing(single="<s> $A", special_tokens=[("<s>", 0)])
    return PreTrainedTokenizerFast(
        tokenizer_object=raw,
        bos_token="<s>",
        eos_token="</s>",
        unk_token=" ",
        additional_special_tokens=SPECIALS[2:],
        chat_template=template,
    )


@pytest.fixture
def backend_for(monkeypatch):
    import torch
    import transformers

    monkeypatch.delenv("MAXIM_LLM_PROMPT_STYLE", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    def build(template: str, **cfg) -> tuple[_PyTorchTransformersBackend, dict]:
        tokenizer, seen = _tokenizer(template), {}
        torch.manual_seed(0)
        shape = transformers.GPT2Config(vocab_size=len(tokenizer), n_positions=512, n_embd=16, n_layer=1, n_head=1)
        model = transformers.GPT2LMHeadModel(shape).eval()
        model.generation_config.eos_token_id = None
        generate = model.generate

        def spy(**kwargs):
            out = generate(**kwargs)
            seen["ids"] = kwargs["input_ids"][0].tolist()
            seen["new"] = out.shape[1] - len(seen["ids"])
            return out

        model.generate = spy
        monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *_a, **_k: tokenizer)
        monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", lambda *_a, **_k: model)
        config = {"model_base": "Org/A", "prompt_style": "chatml", "n_ctx": 400, **cfg}
        return _PyTorchTransformersBackend(LLMConfig(**config)), seen

    return build


def _ask(backend, stop: tuple[str, ...] = ()) -> str:
    return backend.complete_chat("SYS", "USR", max_tokens=30, temperature=0.0, stop=stop)


def test_a_chatml_reply_is_not_ended_by_its_prompt(backend_for) -> None:
    backend, seen = backend_for(CHATML_FILE)
    _ask(backend, stop=("<|im_end|>",))
    assert seen["new"] == 30  # it was 1
    assert backend._tokenizer.decode(seen["ids"]) == "<s>" + _build_prompt(backend.cfg, "SYS", "USR")


@pytest.mark.parametrize("template", [LLAMA2, DEEPSEEK, GEMMA])
def test_another_format_is_rendered_by_the_tokenizer_with_one_start_token(backend_for, template) -> None:
    backend, seen = backend_for(template)
    _ask(backend)
    assert backend.prompt_format.source.startswith("model_file")
    assert seen["ids"].count(0) == 1 and seen["ids"][0] == 0
    shown = backend._tokenizer.decode(seen["ids"])
    assert "<|im_start|>" not in shown and shown.index("SYS") < shown.index("USR")


def test_a_right_llama2_profile_starts_with_one_start_token(backend_for) -> None:
    backend, seen = backend_for(LLAMA2, prompt_style="llama2_chat")
    _ask(backend)
    assert seen["ids"].count(0) == 1 and backend.prompt_format.source == "profile"


def test_a_prompt_longer_than_the_window_is_refused(backend_for) -> None:
    backend, seen = backend_for(CHATML_FILE, n_ctx=30)
    with pytest.raises(BackendContextOverflow):
        _ask(backend)
    assert seen == {}


@pytest.mark.parametrize(("scaling", "own"), [(None, 32), ({"rope_type": "linear", "factor": 4.0}, None)])
def test_the_window_is_read_from_a_real_config(scaling, own) -> None:
    import transformers

    shape = {
        "vocab_size": 8,
        "hidden_size": 8,
        "intermediate_size": 8,
        "num_hidden_layers": 1,
        "num_attention_heads": 1,
    }
    config = transformers.LlamaConfig(max_position_embeddings=32, rope_scaling=scaling, **shape)
    assert _own_window(transformers.LlamaForCausalLM(config)) == own
