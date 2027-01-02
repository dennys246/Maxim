"""#2106: the in-process Hugging Face backend, end to end but for the libraries, which the CI suite does not install.

``torch`` and ``transformers`` are small fakes: numpy arrays for tensors, a one-character-per-token tokenizer, and a
model that writes a scripted reply and asks the stopping criteria after each token, as ``generate`` does.
``test_with_the_real_libraries`` runs the same backend on a tiny random model where they are installed.
"""

from __future__ import annotations

import contextlib
import re
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from maxim.models.language.config import LLMConfig
from maxim.models.language.transformers_backend import _PyTorchTransformersBackend

SPECIALS = ("<s>", "</s>", "<|im_start|>", "<|im_end|>")
CHATML_PROMPT = "<|im_start|>system\nSYS<|im_end|>\n<|im_start|>user\nUSR<|im_end|>\n<|im_start|>assistant\n"


class _Tokenizer:
    """One id per special token or character. ``adds_bos`` is a tokenizer that puts "<s>" before every text."""

    bos_token, bos_token_id, eos_token, eos_token_id = "<s>", 0, "</s>", 1

    def __init__(self, adds_bos: bool = False) -> None:
        self.adds_bos = adds_bos

    def __call__(self, text, *, return_tensors=None, add_special_tokens=True, truncation=False, max_length=None):
        parts = re.findall("|".join(map(re.escape, SPECIALS)) + "|.", text, re.S)
        ids = [SPECIALS.index(p) if p in SPECIALS else ord(p) + 100 for p in parts]
        ids = [0] * (add_special_tokens and self.adds_bos) + ids
        ids = ids[:max_length] if truncation else ids
        return {"input_ids": np.array([ids]), "attention_mask": np.ones((1, len(ids)), dtype=int)}

    def decode(self, ids, skip_special_tokens=False) -> str:
        texts = (SPECIALS[i] if i < 100 else chr(i - 100) for i in ids)
        return "".join(t for t in texts if not (skip_special_tokens and t in SPECIALS))


class _Model:
    def __init__(self, tokenizer: _Tokenizer, reply: str) -> None:
        self.reply = tokenizer(reply, add_special_tokens=False)["input_ids"][0].tolist()
        self.seen: list[int] | None = None
        self.mask_len = self.written = 0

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
    found = SimpleNamespace(tokenizer=_Tokenizer(), reply="reply", model=None, loads=0)

    def load_model(*_a, **_k) -> _Model:
        found.loads += 1
        found.model = _Model(found.tokenizer, found.reply)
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
