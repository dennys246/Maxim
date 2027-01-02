from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

# Separator between the byte-stable cacheable prefix and the dynamic remainder
# inside a ``TOOL_PROMPT|`` payload. ASCII Record Separator (0x1e) — never
# appears in human-readable prompt text, so it is an unambiguous split point.
# The router (``LLMRouter._generate_tool_response``) splits on this to route the
# stable segment into the ``system`` message (where ``cache_control`` lives) and
# the dynamic segment into the ``user`` message. See
# docs/plans/archive/prompt_caching_for_cloud_backends.md Phase 1. Moved here from ``agents/prompt_builder.py``
# (B2, #1352), so the router reads it without loading ``agents``; ``prompt_builder`` re-exports it.
PROMPT_SEGMENT_DELIMITER = "\x1e"


def _mistral_instruct_prompt(system: str, user: str) -> str:
    # Note: llama_cpp adds BOS (<s>) automatically during tokenization.
    # Don't prepend it here or the model sees duplicate <s><s>.
    merged = (str(system or "").strip() + "\n\n" + str(user or "").strip()).strip()
    return f"[INST] {merged} [/INST]"


def _chatml_prompt(system: str, user: str) -> str:
    sys_text = str(system or "").strip()
    user_text = str(user or "").strip()
    return (
        "<|im_start|>system\n"
        + sys_text
        + "<|im_end|>\n"
        + "<|im_start|>user\n"
        + user_text
        + "<|im_end|>\n"
        + "<|im_start|>assistant\n"
    )


def _llama2_chat_prompt(system: str, user: str) -> str:
    sys_text = str(system or "").strip()
    user_text = str(user or "").strip()
    if sys_text:
        return f"<s>[INST] <<SYS>>\n{sys_text}\n<</SYS>>\n\n{user_text} [/INST]"
    return f"<s>[INST] {user_text} [/INST]"


def _llama3_instruct_prompt(system: str, user: str) -> str:
    sys_text = str(system or "").strip()
    user_text = str(user or "").strip()
    prompt = "<|begin_of_text|>"
    if sys_text:
        prompt += f"<|start_header_id|>system<|end_header_id|>\n\n{sys_text}<|eot_id|>"
    prompt += f"<|start_header_id|>user<|end_header_id|>\n\n{user_text}<|eot_id|>"
    prompt += "<|start_header_id|>assistant<|end_header_id|>\n\n"
    return prompt


def _phi_prompt(system: str, user: str) -> str:
    sys_text = str(system or "").strip()
    user_text = str(user or "").strip()
    if sys_text:
        return f"Instruct: {sys_text}\n{user_text}\nOutput:"
    return f"Instruct: {user_text}\nOutput:"


def _phi3_prompt(system: str, user: str) -> str:
    sys_text = str(system or "").strip()
    user_text = str(user or "").strip()
    prompt = ""
    if sys_text:
        prompt += f"<|system|>\n{sys_text}<|end|>\n"
    prompt += f"<|user|>\n{user_text}<|end|>\n<|assistant|>\n"
    return prompt


def _gemma_prompt(system: str, user: str) -> str:
    sys_text = str(system or "").strip()
    user_text = str(user or "").strip()
    if sys_text:
        user_text = f"{sys_text}\n\n{user_text}"
    return f"<start_of_turn>user\n{user_text}<end_of_turn>\n<start_of_turn>model\n"


def _alpaca_prompt(system: str, user: str) -> str:
    sys_text = str(system or "").strip()
    user_text = str(user or "").strip()
    if sys_text:
        return f"### System:\n{sys_text}\n\n### Instruction:\n{user_text}\n\n### Response:\n"
    return f"### Instruction:\n{user_text}\n\n### Response:\n"


def _vicuna_prompt(system: str, user: str) -> str:
    sys_text = str(system or "").strip()
    user_text = str(user or "").strip()
    if sys_text:
        return f"{sys_text}\n\nUSER: {user_text}\nASSISTANT:"
    return f"USER: {user_text}\nASSISTANT:"


_PROMPT_BUILDERS: dict[str, callable] = {
    "mistral_instruct": _mistral_instruct_prompt,
    "chatml": _chatml_prompt,
    "im_start": _chatml_prompt,
    "llama2_chat": _llama2_chat_prompt,
    "llama3_instruct": _llama3_instruct_prompt,
    "phi": _phi_prompt,
    "phi3": _phi3_prompt,
    "gemma": _gemma_prompt,
    "alpaca": _alpaca_prompt,
    "vicuna": _vicuna_prompt,
}


def list_prompt_styles() -> list[str]:
    """Return available prompt styles."""
    return sorted(_PROMPT_BUILDERS.keys())


def _style_key(style: object) -> str:
    return str(style or "").strip().lower().replace("-", "_")


def require_prompt_style(style: object, source: str) -> str:
    """``style``'s builder key, or ``PromptStyleUnknown`` naming ``source`` and the valid styles (#2097). An unknown
    style used to get the Mistral format, so a model trained on another one was prompted wrongly without a warning."""
    from maxim.exceptions import PromptStyleUnknown

    key = _style_key(style)
    if key not in _PROMPT_BUILDERS:
        raise PromptStyleUnknown(
            f"{source}: {style!r} is not a prompt style Maxim knows (one of {', '.join(list_prompt_styles())})"
        )
    return key


def set_by_hand(style: object) -> bool:
    """Whether ``MAXIM_LLM_PROMPT_STYLE`` names ``style``: an explicit instruction, so it is never "only a default" and
    a model file's own template never overrides it (#2097, owner decision 2026-12-31)."""
    named = _style_key(os.getenv("MAXIM_LLM_PROMPT_STYLE"))
    return bool(named) and named == _style_key(style)


DEFAULT_PROMPT_STYLE = "mistral_instruct"
_warned_models: set[str] = set()


def warn_style_never_set(model: str, style: str) -> None:
    """Warn, once per model, that a transformers model is prompted in ``style`` though nothing chose it (#2097). Its
    tokenizer's own template is not read yet (#2106); a llama.cpp model follows its file (``file_chat_format``)."""
    if model in _warned_models:
        return
    _warned_models.add(model)
    logger.warning(
        "No prompt_style is set for the model %s, so its prompts use the '%s' format. Set prompt_style next to the model "
        "if it expects another one (one of %s).",
        model,
        style,
        ", ".join(list_prompt_styles()),
    )


def build_styled_prompt(style: str, system: str, user: str) -> str:
    """The prompt in ``style``, a key :func:`require_prompt_style` returned."""
    return _PROMPT_BUILDERS[style](system, user)


def _build_prompt(cfg: object, system: str, user: str) -> str:
    style = require_prompt_style(getattr(cfg, "prompt_style", None), "the model config's prompt_style")
    return build_styled_prompt(style, system, user)
