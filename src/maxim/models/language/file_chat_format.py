"""The chat format of a local model file, from the template stored in it (#2071, #2097).

Two paths share the reading and the checks here: ``runtime/server_chat_format.py`` turns a template into a server's
command line, and :func:`resolve_prompt_format` picks how a model in this process is prompted. That one keeps the
profile's own prompt, byte for byte, when the file's template is the same format, and otherwise follows the file.

A template is the model file's own program: llama-cpp-python renders it in Jinja's sandbox, with no time limit.
"""

from __future__ import annotations

import hashlib
import logging
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from maxim.exceptions import ChatFormatRefused, GGUFHeaderError
from maxim.models.gguf_header import read_gguf_metadata
from maxim.models.language.prompt_formats import (
    build_styled_prompt,
    list_prompt_styles,
    require_prompt_style,
    set_by_hand,
)
from maxim.utils.optional_deps import require_optional_dependency

logger = logging.getLogger(__name__)

_TOKENS = "tokenizer.ggml.tokens"
_SYSTEM_PROBE, _USER_PROBE = "maxim-system-probe", "maxim-user-probe"

# What a template of each style contains, and what it does not. The other styles have no marker of their own, so a file
# with a template never counts as one of them. ``<|im_sep|>`` is Phi-4's: it opens turns as ChatML does, then differs.
_STYLE_MARKERS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "chatml": (("<|im_start|>",), ("<|im_sep|>",)),
    "im_start": (("<|im_start|>",), ("<|im_sep|>",)),
    "llama3_instruct": (("<|start_header_id|>",), ()),
    "gemma": (("<start_of_turn>",), ()),
    "phi3": (("<|user|>", "<|end|>"), ()),
    "llama2_chat": (("[INST]", "<<SYS>>"), ()),
    "mistral_instruct": (("[INST]",), ("<<SYS>>",)),
}

# Put in front of a template that can't take a system message. The server's tokenizer-config formatter appends an empty
# assistant message in place of ``add_generation_prompt``; it is dropped here, or a template would close the turn.
FOLD_SYSTEM = (
    "{%- if messages and messages[-1]['role'] == 'assistant' and not messages[-1]['content'] -%}"
    "{%- set messages = messages[:-1] -%}"
    "{%- endif -%}"
    "{%- set add_generation_prompt = true -%}"
    "{%- if messages and messages[0]['role'] == 'system' -%}"
    "{%- if messages | length > 1 and messages[1]['role'] == 'user' -%}"
    "{%- set lead = messages[0]['content'] ~ '\\n\\n' if messages[0]['content'] else '' -%}"
    "{%- set messages = [{'role': 'user', 'content': lead ~ messages[1]['content']}] + messages[2:] -%}"
    "{%- else -%}"
    "{%- set messages = [{'role': 'user', 'content': messages[0]['content']}] + messages[1:] -%}"
    "{%- endif -%}"
    "{%- endif -%}"
)


@dataclass(frozen=True)
class FileTemplate:
    """What a model file says about its own chat format. In-process only (never persisted or sent), so CC3 does not
    apply. ``text`` is "" when the file has no template."""

    text: str
    bos: str
    eos: str

    def is_style(self, style: str) -> bool:
        """Whether the template is the format ``style`` (a builder key of ``prompt_formats``) writes."""
        needs, never = _STYLE_MARKERS.get(style, ((), ()))
        return bool(needs) and all(m in self.text for m in needs) and not any(m in self.text for m in never)


def _token(values: dict[bytes, Any], name: str) -> str:
    """The text of the ``bos`` or ``eos`` token, or "" when the file names none (a server then falls back to a default
    this does not know)."""
    tokens, index = values.get(_TOKENS.encode()), values.get(f"tokenizer.ggml.{name}_token_id".encode())
    if not isinstance(tokens, list) or not isinstance(index, int) or not 0 <= index < len(tokens):
        return ""
    return bytes(tokens[index]).decode("utf-8", errors="replace")


def read_file_template(model_path: str | os.PathLike[str]) -> FileTemplate:
    """The model file's chat template and special tokens. Raises ``GGUFHeaderError`` or ``OSError`` when the header
    can't be read."""
    values = read_gguf_metadata(model_path, string_arrays=(_TOKENS,))
    raw = values.get(b"tokenizer.chat_template")
    text = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else ""
    return FileTemplate(text=text if text.strip() else "", bos=_token(values, "bos"), eos=_token(values, "eos"))


def carries_both(formatter: Any) -> tuple[bool, str]:
    """Whether ``formatter`` puts the system text, then the user text, in the prompt; and why not."""
    messages = [{"role": "system", "content": _SYSTEM_PROBE}, {"role": "user", "content": _USER_PROBE}]
    try:
        prompt = str(formatter(messages=messages).prompt)
    except Exception as e:  # the template is the model file's own program: any failure means "this one can't"
        logger.debug("chat template refused a system message", exc_info=True)
        return False, f"it raised {type(e).__name__}"  # not its text: a hot-swap returns this to a peer
    if not -1 < prompt.find(_SYSTEM_PROBE) < prompt.find(_USER_PROBE):
        return False, "it leaves out the system or the user text"
    between = prompt.split(_SYSTEM_PROBE, 1)[1].split(_USER_PROBE, 1)[0]
    opens_reply = prompt.rsplit(_USER_PROBE, 1)[1].strip()
    if opens_reply and opens_reply in between:  # some Phi-3 files: the model sees a question already answered
        return False, "it opens a reply straight after the system text"
    return True, ""


@dataclass(frozen=True)
class PromptFormat:
    """How a model in this process is prompted. In-process only, so CC3 does not apply. ``name`` and ``source``
    (``profile``, ``model_file`` or ``model_file_folded``) are what a sim report says (#2096); ``stop`` is added to the
    config's stop words."""

    name: str
    source: str
    build: Callable[[str, str], str]
    stop: tuple[str, ...] = ()


def _styled(style: str) -> PromptFormat:
    return PromptFormat(
        name=style, source="profile", build=lambda system, user: build_styled_prompt(style, system, user)
    )


def resolve_prompt_format(
    model_path: str | os.PathLike[str], prompt_style: str, *, style_omitted: bool
) -> PromptFormat:
    """How to prompt the model file at ``model_path`` in this process. ``prompt_style`` is the config's, and
    ``style_omitted`` says nothing chose it, so it is only a default.

    Raises :class:`~maxim.exceptions.ChatFormatRefused` when neither the file nor the config names a format, or the
    file's own can't carry both texts, and ``PromptStyleUnknown`` for a style that does not exist."""
    name = Path(model_path).name
    style = require_prompt_style(prompt_style, "the model config's prompt_style")
    by_hand = set_by_hand(style)
    chosen = by_hand or not style_omitted
    try:
        file, why = read_file_template(model_path), "it has no chat template in its file"
    except (GGUFHeaderError, OSError) as e:
        logger.warning("chat format: can't read the header of %s: %s", model_path, e)
        file, why = FileTemplate("", "", ""), "its header can't be read"
    if not file.text:
        if not chosen:
            raise ChatFormatRefused(
                f"{name}: no chat format is known for this model: {why}, and no prompt_style is set next to it "
                f"(one of {', '.join(list_prompt_styles())})"
            )
        logger.warning("%s: %s, so its prompts use the '%s' format unchecked", name, why, style)
        return _styled(style)
    if chosen and file.is_style(style):
        return _styled(style)
    if by_hand:
        logger.warning(
            "%s: MAXIM_LLM_PROMPT_STYLE says '%s', but the file's own chat template is another format; using '%s' "
            "as asked",
            name,
            style,
            style,
        )
        return _styled(style)
    if chosen:
        logger.warning(
            "%s: its prompt_style is '%s', but the file's own chat template is another format; using the file's",
            name,
            style,
        )
    return _from_template(name, file)


def _from_template(name: str, file: FileTemplate) -> PromptFormat:
    formats = require_optional_dependency(
        "llama_cpp.llama_chat_format", extra="llm-llama", feature="Local llama.cpp backend"
    )

    def compiled(template: str) -> Any:
        return formats.Jinja2ChatFormatter(template=template, eos_token=file.eos, bos_token=file.bos)

    try:
        formatter, folded = compiled(file.text), compiled(FOLD_SYSTEM + file.text)
    except Exception as e:  # the file's own program: any failure to compile means it can't be used
        logger.warning("the chat template of %s does not compile", name, exc_info=True)
        raise ChatFormatRefused(f"{name}: the chat template in its file does not compile") from e
    label, source = "chat_template.default", "model_file"
    ok, why = carries_both(formatter)
    if not ok:
        ok, why_folded = carries_both(folded)
        if not ok:
            raise ChatFormatRefused(
                f"{name}: the chat template in its file can't carry a system message ({why}), nor with it folded into "
                f"the user message ({why_folded})"
            )
        logger.info("%s takes no system message (%s): it is folded into the user message", name, why)
        digest = hashlib.sha256((FOLD_SYSTEM + file.text).encode("utf-8")).hexdigest()[:32]
        formatter, label, source = folded, f"chat_template.folded:{digest}", "model_file_folded"

    def build(system: str, user: str) -> str:
        # Always both messages, a blank one too: it is the shape proven above, and with no system message some templates
        # write one of their own (Qwen's) or take the user's text for it.
        texts = (("system", system), ("user", user))
        messages = [{"role": role, "content": str(text or "").strip()} for role, text in texts]
        try:
            return str(formatter(messages=messages).prompt)
        except Exception as e:  # the file's own program: it took the probe's texts and not these
            logger.warning("the chat template of %s failed on a prompt", name, exc_info=True)
            raise ChatFormatRefused(f"{name}: the chat template in its file failed on a prompt") from e

    return PromptFormat(name=label, source=source, build=build, stop=(file.eos,) if file.eos else ())
