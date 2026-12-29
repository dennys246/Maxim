"""Which chat format a spawned llama-cpp-server is started with (#2071).

Every spawn used to pass ``--chat_format chatml``, so a Mistral, Llama, Gemma or Phi model got prompts in markers it
was not trained on, and nothing said so. Now:

- a ChatML profile keeps the exact flag it had;
- any other profile uses the chat template stored in the model file;
- a template that refuses or drops a system message is wrapped, so the system text leads the first user message;
- a model with no usable template is refused by name (:class:`~maxim.exceptions.ServerChatFormatError`).

The template is always NAMED on the command line. With no ``--chat_format``, llama-cpp-python guesses, and for Mistral
it picks a built-in format that drops the system message. Each choice is proven by rendering a system and a user
message through the server library's own formatter and finding both texts, in order, in the result.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from maxim.exceptions import GGUFHeaderError, ServerChatFormatError
from maxim.models.gguf_header import read_gguf_metadata
from maxim.utils.atomic_io import atomic_write_json
from maxim.utils.format_version import with_format_version
from maxim.utils.optional_deps import require_optional_dependency
from maxim.utils.paths import resolve_user_state

logger = logging.getLogger(__name__)

_CHATML_STYLES = frozenset({"chatml", "im_start"})
_TOKENS = "tokenizer.ggml.tokens"
_SYSTEM_PROBE, _USER_PROBE = "maxim-system-probe", "maxim-user-probe"

# Put in front of a template that can't take a system message. The server's tokenizer-config formatter appends an empty
# assistant message in place of ``add_generation_prompt``; it is dropped here, or a template would close the turn.
_FOLD_SYSTEM = (
    "{%- if messages and messages[-1]['role'] == 'assistant' and not messages[-1]['content'] -%}"
    "{%- set messages = messages[:-1] -%}"
    "{%- endif -%}"
    "{%- set add_generation_prompt = true -%}"
    "{%- if messages and messages[0]['role'] == 'system' -%}"
    "{%- if messages | length > 1 and messages[1]['role'] == 'user' -%}"
    "{%- set messages = [{'role': 'user', 'content': messages[0]['content'] ~ '\\n\\n' ~ messages[1]['content']}]"
    " + messages[2:] -%}"
    "{%- else -%}"
    "{%- set messages = [{'role': 'user', 'content': messages[0]['content']}] + messages[1:] -%}"
    "{%- endif -%}"
    "{%- endif -%}"
)


@dataclass(frozen=True)
class ServerChatFormat:
    """The chat-format part of a server's command line. In-process only (never persisted or sent), so CC3 does not
    apply. ``source`` says where it came from, for the log: ``profile``, ``model_file`` or ``model_file_folded``."""

    args: tuple[str, ...]
    source: str


#: What every spawn passed before #2071, and what a ChatML profile still passes.
CHATML = ServerChatFormat(args=("--chat_format", "chatml"), source="profile")


def _token(values: dict[bytes, Any], name: str) -> str:
    """The text of the ``bos`` or ``eos`` token, or "" when the file names none (as the server does)."""
    tokens, index = values.get(_TOKENS.encode()), values.get(f"tokenizer.ggml.{name}_token_id".encode())
    if not isinstance(tokens, list) or not isinstance(index, int) or not 0 <= index < len(tokens):
        return ""
    return bytes(tokens[index]).decode("utf-8", errors="replace")


def _carries_both(formatter: Any) -> tuple[bool, str]:
    """Whether ``formatter`` puts the system text, then the user text, in the prompt; and why not."""
    messages = [{"role": "system", "content": _SYSTEM_PROBE}, {"role": "user", "content": _USER_PROBE}]
    try:
        prompt = str(formatter(messages=messages).prompt)
    except Exception as e:  # the template is the model file's own program: any failure means "this one can't"
        logger.debug("chat template refused a system message", exc_info=True)
        return False, f"{type(e).__name__}: {e}"
    if -1 < prompt.find(_SYSTEM_PROBE) < prompt.find(_USER_PROBE):
        return True, ""
    return False, "it leaves out the system or the user text"


def _write_folded_config(config: dict[str, str]) -> Path:
    """The tokenizer config the server reads at startup, named by its content, so two models never share one."""
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode("utf-8")).hexdigest()[:32]
    path = resolve_user_state(f"util/chat_templates/{digest}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(str(path), with_format_version(dict(config)))
    return path


def resolve_server_chat_format(model_path: str | os.PathLike[str], prompt_style: str) -> ServerChatFormat:
    """The chat format to start a server for this model with. ``prompt_style`` is the profile's.

    Raises :class:`ServerChatFormatError` when the model file has no template, or none that carries both texts."""
    if str(prompt_style or "").strip().lower().replace("-", "_") in _CHATML_STYLES:
        return CHATML
    name = Path(model_path).name
    try:
        values = read_gguf_metadata(model_path, string_arrays=(_TOKENS,))
    except (GGUFHeaderError, OSError) as e:
        raise ServerChatFormatError(f"can't read the chat template of {name}: {e}", model_name=name) from e
    raw = values.get(b"tokenizer.chat_template")
    if not isinstance(raw, bytes) or not raw.strip():
        raise ServerChatFormatError(
            f"{name} has no chat template in its file, and its profile's prompt style is {prompt_style!r}, not "
            "chatml. Use a model file that includes its chat template.",
            model_name=name,
        )
    template = raw.decode("utf-8", errors="replace")
    bos, eos = _token(values, "bos"), _token(values, "eos")
    if not eos:  # the server stops on this text, and an empty stop text cuts every reply to nothing
        raise ServerChatFormatError(f"{name} names no end-of-text token", model_name=name)
    formats = require_optional_dependency(
        "llama_cpp.llama_chat_format", extra="llm-server", feature="local LLM server chat formats"
    )
    try:
        ok, why = _carries_both(formats.Jinja2ChatFormatter(template=template, eos_token=eos, bos_token=bos))
    except Exception as e:  # a template that does not compile: folding can't help it either
        raise ServerChatFormatError(f"the chat template of {name} does not compile: {e}", model_name=name) from e
    if ok:
        return ServerChatFormat(args=("--chat_format", "chat_template.default"), source="model_file")
    if not bos:  # this server format stops on the start token's text too
        raise ServerChatFormatError(
            f"the chat template of {name} can't carry a system message ({why}), and the file names no start token, "
            "which folding it into the user message needs",
            model_name=name,
        )
    config = {"chat_template": _FOLD_SYSTEM + template, "bos_token": bos, "eos_token": eos}
    try:
        folded, why_folded = _carries_both(formats.hf_tokenizer_config_to_chat_formatter(dict(config)))
    except Exception as e:
        folded, why_folded = False, f"{type(e).__name__}: {e}"
        logger.debug("the folded chat template of %s does not compile", name, exc_info=True)
    if not folded:
        raise ServerChatFormatError(
            f"the chat template of {name} can't carry a system message ({why}), nor with it folded into the user "
            f"message ({why_folded})",
            model_name=name,
        )
    logger.info("%s takes no system message (%s): it is folded into the first user message", name, why)
    path = _write_folded_config(config)
    return ServerChatFormat(
        args=("--chat_format", "hf-tokenizer-config", "--hf_tokenizer_config_path", str(path)),
        source="model_file_folded",
    )
