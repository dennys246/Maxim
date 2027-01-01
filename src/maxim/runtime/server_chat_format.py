"""Which chat format a spawned llama-cpp-server is started with (#2071).

Every spawn used to pass ``--chat_format chatml``, so a Mistral, Llama, Gemma or Phi model got prompts in markers it
was not trained on, and nothing said so. Now:

- a ChatML profile keeps the exact flag it had, unless the model file's own template is another format;
- any other profile uses the chat template stored in the model file;
- a template that refuses or drops a system message is wrapped, so the system text leads the first user message;
- a model with no usable template is refused by name (:class:`~maxim.exceptions.ServerChatFormatError`).

The template is always NAMED on the command line. With no ``--chat_format``, llama-cpp-python guesses, and for Mistral
it picks a built-in format that drops the system message. Each choice is proven by rendering a system and a user
message through the server library's own formatter and finding both texts, in order, in the result. The template is the
model file's own program: the library runs it in Jinja's sandbox, here and in the server, with no time limit.

The folded form covers what Maxim sends, one system and one user message of plain text. It fails on a second system
message or on turns out of order, as the model's own template does, and it can't use ``strftime_now`` or ``{% break %}``
(the server gives those to a template it loads from the model file only).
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
_CHATML_MARKER = "<|im_start|>"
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
    "{%- set lead = messages[0]['content'] ~ '\\n\\n' if messages[0]['content'] else '' -%}"
    "{%- set messages = [{'role': 'user', 'content': lead ~ messages[1]['content']}] + messages[2:] -%}"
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

    @property
    def name(self) -> str:
        """The format for a report (#2096): the ``--chat_format`` value, plus the content digest of a folded template.
        Never the template's path, which holds the user's home folder."""
        value = self.args[1]
        return f"{value}:{Path(self.args[3]).stem}" if self.source == "model_file_folded" else value


#: What every spawn passed before #2071, and what a ChatML profile still passes.
CHATML = ServerChatFormat(args=("--chat_format", "chatml"), source="profile")


def _token(values: dict[bytes, Any], name: str) -> str:
    """The text of the ``bos`` or ``eos`` token, or "" when the file names none (the server then
    falls back to a default this does not know)."""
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
        return False, f"it raised {type(e).__name__}"  # not its text: a hot-swap returns this to a peer
    if not -1 < prompt.find(_SYSTEM_PROBE) < prompt.find(_USER_PROBE):
        return False, "it leaves out the system or the user text"
    between = prompt.split(_SYSTEM_PROBE, 1)[1].split(_USER_PROBE, 1)[0]
    opens_reply = prompt.rsplit(_USER_PROBE, 1)[1].strip()
    if opens_reply and opens_reply in between:  # some Phi-3 files: the model sees a question already answered
        return False, "it opens a reply straight after the system text"
    return True, ""


def _write_folded_config(config: dict[str, str]) -> Path:
    """The tokenizer config the server reads at startup, named by its content, so two models never share one."""
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode("utf-8")).hexdigest()[:32]
    path = resolve_user_state(f"util/chat_templates/{digest}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(str(path), with_format_version(dict(config)))
    return path


def _profile_is_chatml(prompt_style: str) -> bool:
    return str(prompt_style or "").strip().lower().replace("-", "_") in _CHATML_STYLES


def _read_model(model_path: str | os.PathLike[str], name: str) -> dict[bytes, Any]:
    """The model file's metadata. A refusal names the file, never its path: a hot-swap returns it to a peer."""
    try:
        return read_gguf_metadata(model_path, string_arrays=(_TOKENS,))
    except (GGUFHeaderError, OSError) as e:
        logger.warning("chat format: can't read the header of %s: %s", model_path, e)
        why = (e.strerror or type(e).__name__) if isinstance(e, OSError) else "it is damaged or not a GGUF file"
        raise ServerChatFormatError(f"can't read the chat template of {name}: {why}", model_name=name) from e


def resolve_server_chat_format(model_path: str | os.PathLike[str], prompt_style: str) -> ServerChatFormat:
    """The chat format to start a server for this model with. ``prompt_style`` is the profile's.

    A ChatML profile keeps ``CHATML`` unless the file's own template is a different format: ``maxim model add`` infers
    "chatml" from "qwen" in a name, and DeepSeek-R1-Distill-Qwen is not ChatML.

    Raises :class:`ServerChatFormatError` when the model file has no template, or none that carries both texts."""
    name = Path(model_path).name
    chatml = _profile_is_chatml(prompt_style)
    try:
        values = _read_model(model_path, name)
    except ServerChatFormatError:
        if chatml:  # what the profile declares; a file the server can't read either fails there, by name
            return CHATML
        raise
    raw = values.get(b"tokenizer.chat_template")
    template = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else ""
    if chatml:
        if not template.strip() or _CHATML_MARKER in template:
            return CHATML
        logger.warning("%s: its profile says ChatML, but its own template is another format; using its own", name)
    if not template.strip():
        raise ServerChatFormatError(
            f"{name} has no chat template in its file (common for phi-2 and Llama 2 files). Use a model file that "
            "includes one, or another model.",
            model_name=name,
        )
    bos, eos = _token(values, "bos"), _token(values, "eos")
    if not eos:  # the server stops on this text, and an empty stop text cuts every reply to nothing
        raise ServerChatFormatError(f"{name} names no end-of-text token", model_name=name)
    return _format_from_template(name, template, bos, eos)


def _format_from_template(name: str, template: str, bos: str, eos: str) -> ServerChatFormat:
    formats = require_optional_dependency(
        "llama_cpp.llama_chat_format", extra="llm-server", feature="local LLM server chat formats"
    )
    try:
        ok, why = _carries_both(formats.Jinja2ChatFormatter(template=template, eos_token=eos, bos_token=bos))
    except Exception as e:  # a template that does not compile: folding can't help it either
        logger.warning("the chat template of %s does not compile", name, exc_info=True)
        raise ServerChatFormatError(f"the chat template of {name} does not compile", model_name=name) from e
    if ok:
        return ServerChatFormat(args=("--chat_format", "chat_template.default"), source="model_file")
    # The server format below also stops on its ``bos_token``, and Mistral's "<s>" is an HTML tag a reply may contain:
    # the template gets the real token by ``set``, and the config names the end token twice.
    set_bos = "{%- set bos_token = " + json.dumps(bos, ensure_ascii=False) + " -%}"
    config = {"chat_template": set_bos + _FOLD_SYSTEM + template, "bos_token": eos, "eos_token": eos}
    try:
        folded, why_folded = _carries_both(formats.hf_tokenizer_config_to_chat_formatter(dict(config)))
    except Exception as e:  # valid for the first formatter only (it alone knows ``{% break %}``)
        logger.debug("the folded chat template of %s does not compile", name, exc_info=True)
        folded, why_folded = False, type(e).__name__
    if not folded:
        raise ServerChatFormatError(
            f"the chat template of {name} can't carry a system message ({why}), nor with it folded into the user "
            f"message ({why_folded})",
            model_name=name,
        )
    try:
        path = _write_folded_config(config)
    except OSError as e:
        logger.warning("chat format: can't write the folded template of %s: %s", name, e)
        raise ServerChatFormatError(
            f"can't write the chat template of {name} to the Maxim data folder: {e.strerror or type(e).__name__}",
            model_name=name,
        ) from e
    logger.info("%s takes no system message (%s): it is folded into the first user message", name, why)
    return ServerChatFormat(
        args=("--chat_format", "hf-tokenizer-config", "--hf_tokenizer_config_path", str(path)),
        source="model_file_folded",
    )


def reused_server_warning(model_path: str, prompt_style: str, port: int) -> str | None:
    """What to tell the user about a server this process did not start, or None when its format is right: one left
    running by Maxim 1.3.7 or older sends every model ChatML (#2071). The server is never stopped or asked."""
    from maxim.runtime.llm_spawn_record import RecordsNotTrusted, identity_mismatch, process_argv, read_records

    already = f"the model server already on port {port} was not started by this process"
    try:
        expected = resolve_server_chat_format(model_path, prompt_style)
    except ServerChatFormatError as e:  # says nothing about the server: it may have been started with a right format
        return f"{already}, and Maxim can't check its chat format: {e}"
    if expected == CHATML:
        return None
    running = None
    try:
        for rec in read_records(port):
            argv = [] if identity_mismatch(rec, port) else process_argv(rec.pid) or []
            if "--chat_format" in argv[:-1]:
                running = argv[argv.index("--chat_format") + 1]
    except RecordsNotTrusted as e:
        logger.debug("chat format of the server on port %d not read: %s", port, e)
    needs = f"{Path(model_path).name} needs `--chat_format {expected.args[1]}`"
    fix = "stop it and let Maxim start it"
    if running is None:
        return f"{already}, and Maxim can't check its chat format. {needs}; if it was started without that, {fix}."
    if running == expected.args[1]:
        return None
    return f"{already} and uses `--chat_format {running}`, but {needs}: {fix}, or prompts have the wrong format."
