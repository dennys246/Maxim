"""#2071: a spawned server gets a chat format the model was trained on, and the system prompt always reaches it.

The model files here are header-only GGUFs written by the test; the rendering is the server library's own.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from maxim.exceptions import GGUFHeaderError, ServerChatFormatError
from maxim.models.gguf_header import read_gguf_metadata
from maxim.runtime import lane_backends
from maxim.runtime import server_chat_format as scf
from maxim.runtime.local_server_spawner import LocalServerSpawner
from maxim.runtime.server_chat_format import CHATML, resolve_server_chat_format

BOS, EOS = "<s>", "</s>"

LLAMA3 = (
    "{% for message in messages %}{% set content = '<|start_header_id|>' + message['role'] + '<|end_header_id|>\n\n'"
    " + message['content'] | trim + '<|eot_id|>' %}{% if loop.index0 == 0 %}{% set content = bos_token + content %}"
    "{% endif %}{{ content }}{% endfor %}{% if add_generation_prompt %}"
    "{{ '<|start_header_id|>assistant<|end_header_id|>\n\n' }}{% endif %}"
)
LLAMA2 = (
    "{% if messages[0]['role'] == 'system' %}{% set rest = messages[1:] %}{% set sys = '<<SYS>>\n' + "
    "messages[0]['content'] + '\n<</SYS>>\n\n' %}{% else %}{% set rest = messages %}{% set sys = '' %}{% endif %}"
    "{% for m in rest %}{% if m['role'] == 'user' %}{{ bos_token + '[INST] ' + (sys if loop.index0 == 0 else '') + "
    "m['content'] + ' [/INST]' }}{% else %}{{ ' ' + m['content'] + ' ' + eos_token }}{% endif %}{% endfor %}"
)
MISTRAL = (  # refuses a system role
    "{{ bos_token }}{% for message in messages %}{% if (message['role'] == 'user') != (loop.index0 % 2 == 0) %}"
    "{{ raise_exception('Conversation roles must alternate user/assistant') }}{% endif %}"
    "{% if message['role'] == 'user' %}{{ '[INST] ' + message['content'] + ' [/INST]' }}"
    "{% elif message['role'] == 'assistant' %}{{ message['content'] + eos_token }}{% endif %}{% endfor %}"
)
GEMMA = (  # refuses a system role
    "{{ bos_token }}{% if messages[0]['role'] == 'system' %}{{ raise_exception('System role not supported') }}"
    "{% endif %}{% for message in messages %}{% set role = 'model' if message['role'] == 'assistant' else "
    "message['role'] %}{{ '<start_of_turn>' + role + '\n' + message['content'] | trim + '<end_of_turn>\n' }}"
    "{% endfor %}{% if add_generation_prompt %}{{ '<start_of_turn>model\n' }}{% endif %}"
)
PHI3_AS_USER = (  # bartowski's Phi-3 file: the system text becomes a user turn with an EMPTY reply after it
    "{{ bos_token }}{% for message in messages %}{% if message['role'] in ['user', 'system'] %}"
    "{{ '<|user|>\n' + message['content'] + '<|end|>\n<|assistant|>\n' }}{% elif message['role'] == 'assistant' %}"
    "{{ message['content'] + '<|end|>\n' }}{% endif %}{% endfor %}"
)
DEEPSEEK = (  # a "qwen" in the model's name, and not ChatML
    "{{ bos_token }}{% if messages[0]['role'] == 'system' %}{{ messages[0]['content'] }}{% endif %}"
    "{% for m in messages %}{% if m['role'] == 'user' %}{{ '<User>' + m['content'] }}{% endif %}{% endfor %}"
    "{% if add_generation_prompt %}{{ '<Assistant>' }}{% endif %}"
)
CHATML_FILE = (
    "{% for m in messages %}{{ '<|im_start|>' + m['role'] + '\n' + m['content'] + '<|im_end|>\n' }}{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
)
PHI3 = (  # DROPS a system message without a word
    "{{ bos_token }}{% for message in messages %}{% if message['role'] == 'user' %}"
    "{{ '<|user|>\n' + message['content'] + '<|end|>\n<|assistant|>\n' }}{% elif message['role'] == 'assistant' %}"
    "{{ message['content'] + '<|end|>\n' }}{% endif %}{% endfor %}"
)


def _s(text: str) -> bytes:
    raw = text.encode()
    return struct.pack("<Q", len(raw)) + raw


def write_gguf(path: Path, template: str | None, *, bos: bool = True, eos: bool = True) -> Path:
    """A header-only GGUF: a token list, the special-token ids and a chat template."""
    kvs = [_s("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, 3) + _s("<unk>") + _s(BOS) + _s(EOS)]
    if bos:
        kvs.append(_s("tokenizer.ggml.bos_token_id") + struct.pack("<II", 4, 1))
    if eos:
        kvs.append(_s("tokenizer.ggml.eos_token_id") + struct.pack("<II", 4, 2))
    if template is not None:
        kvs.append(_s("tokenizer.chat_template") + struct.pack("<I", 8) + _s(template))
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, len(kvs)) + b"".join(kvs))
    return path


def render(fmt: scf.ServerChatFormat, template: str, messages: list[dict[str, str]]) -> str:
    """The prompt the server builds from ``fmt``'s own command-line arguments."""
    lib = pytest.importorskip("llama_cpp.llama_chat_format")
    if fmt.args == ("--chat_format", "chat_template.default"):
        return lib.Jinja2ChatFormatter(template=template, eos_token=EOS, bos_token=BOS)(messages=messages).prompt
    assert fmt.args[:3] == ("--chat_format", "hf-tokenizer-config", "--hf_tokenizer_config_path")
    config = json.loads(Path(fmt.args[3]).read_text())
    return lib.hf_tokenizer_config_to_chat_formatter(config)(messages=messages).prompt


MESSAGES = [{"role": "system", "content": "SYS"}, {"role": "user", "content": "USR"}]


@pytest.fixture(autouse=True)
def _state(tmp_path, monkeypatch):
    monkeypatch.setattr(scf, "resolve_user_state", lambda rel: tmp_path / "state" / rel)


@pytest.mark.parametrize("style", ["chatml", "ChatML", "im_start", "im-start"])
def test_a_chatml_profile_keeps_the_exact_flag(tmp_path, style):
    assert CHATML.args == ("--chat_format", "chatml")
    for template in (CHATML_FILE, None):
        assert resolve_server_chat_format(write_gguf(tmp_path / "m.gguf", template), style) is CHATML
    assert resolve_server_chat_format("/no/such/file.gguf", style) is CHATML


def test_a_file_that_is_not_chatml_wins_over_a_profile_that_says_so(tmp_path, caplog):
    """``maxim model add`` infers chatml from "qwen" in DeepSeek-R1-Distill-Qwen's name."""
    pytest.importorskip("llama_cpp.llama_chat_format")
    fmt = resolve_server_chat_format(write_gguf(tmp_path / "r1-qwen.gguf", DEEPSEEK), "chatml")
    assert fmt.source == "model_file"
    assert render(fmt, DEEPSEEK, MESSAGES) == "<s>SYS<User>USR<Assistant>"
    assert "r1-qwen.gguf" in caplog.text and "ChatML" in caplog.text


def test_phi4_is_not_chatml(tmp_path):
    """It opens a turn as ChatML does, then writes ``<|im_sep|>`` where ChatML has a line break (#2097)."""
    pytest.importorskip("llama_cpp.llama_chat_format")
    template = (
        "{% for m in messages %}{{ '<|im_start|>' + m['role'] + '<|im_sep|>' + m['content'] + '<|im_end|>' }}"
        "{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant<|im_sep|>' }}{% endif %}"
    )
    fmt = resolve_server_chat_format(write_gguf(tmp_path / "phi-4.gguf", template), "chatml")
    assert fmt.source == "model_file"
    assert render(fmt, template, MESSAGES).startswith("<|im_start|>system<|im_sep|>SYS<|im_end|>")


@pytest.mark.parametrize(
    ("style", "template", "source", "expected"),
    [
        (
            "llama3_instruct",
            LLAMA3,
            "model_file",
            "<s><|start_header_id|>system<|end_header_id|>\n\nSYS<|eot_id|><|start_header_id|>user<|end_header_id|>"
            "\n\nUSR<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",
        ),
        ("llama2_chat", LLAMA2, "model_file", "<s>[INST] <<SYS>>\nSYS\n<</SYS>>\n\nUSR [/INST]"),
        ("mistral_instruct", MISTRAL, "model_file_folded", "<s>[INST] SYS\n\nUSR [/INST]"),
        (
            "gemma",
            GEMMA,
            "model_file_folded",
            "<s><start_of_turn>user\nSYS\n\nUSR<end_of_turn>\n<start_of_turn>model\n",
        ),
        ("phi3", PHI3, "model_file_folded", "<s><|user|>\nSYS\n\nUSR<|end|>\n<|assistant|>\n"),
        ("phi3", PHI3_AS_USER, "model_file_folded", "<s><|user|>\nSYS\n\nUSR<|end|>\n<|assistant|>\n"),
    ],
)
def test_each_model_family_gets_its_own_markers_and_the_system_text(tmp_path, style, template, source, expected):
    pytest.importorskip("llama_cpp.llama_chat_format")
    fmt = resolve_server_chat_format(write_gguf(tmp_path / "m.gguf", template), style)
    assert fmt.source == source
    # The whole prompt: a trailing end-of-turn after the reply marker would tell the model its turn is over.
    assert render(fmt, template, MESSAGES) == expected


def test_the_folded_format_does_not_stop_on_the_start_token(tmp_path):
    """Mistral's start token is ``<s>``, an HTML tag: a reply that uses it was cut short there."""
    lib = pytest.importorskip("llama_cpp.llama_chat_format")
    fmt = resolve_server_chat_format(write_gguf(tmp_path / "m.gguf", MISTRAL), "mistral_instruct")
    config = json.loads(Path(fmt.args[3]).read_text())
    assert set(lib.hf_tokenizer_config_to_chat_formatter(config)(messages=MESSAGES).stop) == {EOS}


def test_an_empty_system_message_adds_nothing(tmp_path):
    pytest.importorskip("llama_cpp.llama_chat_format")
    fmt = resolve_server_chat_format(write_gguf(tmp_path / "m.gguf", MISTRAL), "mistral_instruct")
    chat = [{"role": "system", "content": ""}, {"role": "user", "content": "USR"}]
    assert render(fmt, MISTRAL, chat) == "<s>[INST] USR [/INST]"


def test_a_file_that_names_no_start_token_still_folds(tmp_path):
    pytest.importorskip("llama_cpp.llama_chat_format")
    fmt = resolve_server_chat_format(write_gguf(tmp_path / "m.gguf", MISTRAL, bos=False), "mistral_instruct")
    assert render(fmt, MISTRAL, MESSAGES) == "[INST] SYS\n\nUSR [/INST]"


@pytest.mark.parametrize("template", [MISTRAL, GEMMA, PHI3])
def test_folding_leaves_a_prompt_with_no_system_message_alone(tmp_path, template):
    lib = pytest.importorskip("llama_cpp.llama_chat_format")
    fmt = resolve_server_chat_format(write_gguf(tmp_path / "m.gguf", template), "other")
    chat = [
        {"role": "user", "content": "A"},
        {"role": "assistant", "content": "B"},
        {"role": "user", "content": "C"},
    ]
    own = lib.Jinja2ChatFormatter(template=template, eos_token=EOS, bos_token=BOS)(messages=chat).prompt
    assert render(fmt, template, chat) == own


def test_a_system_message_with_no_user_after_it_becomes_the_user_message(tmp_path):
    pytest.importorskip("llama_cpp.llama_chat_format")
    fmt = resolve_server_chat_format(write_gguf(tmp_path / "m.gguf", MISTRAL), "mistral_instruct")
    assert render(fmt, MISTRAL, [{"role": "system", "content": "SYS"}]) == "<s>[INST] SYS [/INST]"


def test_the_folded_config_is_versioned_and_named_by_its_content(tmp_path):
    pytest.importorskip("llama_cpp.llama_chat_format")
    a = resolve_server_chat_format(write_gguf(tmp_path / "a.gguf", MISTRAL), "mistral_instruct").args[3]
    again = resolve_server_chat_format(write_gguf(tmp_path / "b.gguf", MISTRAL), "mistral_instruct").args[3]
    other = resolve_server_chat_format(write_gguf(tmp_path / "c.gguf", GEMMA), "gemma").args[3]
    assert a == again != other
    assert json.loads(Path(a).read_text())["_format_version"] == "1.0"


def test_a_changed_config_file_is_rewritten_before_the_next_start(tmp_path):
    """Why the file is not on the agent write-deny list (test_1806_control_plane_completeness.py)."""
    pytest.importorskip("llama_cpp.llama_chat_format")
    model = write_gguf(tmp_path / "m.gguf", MISTRAL)
    path = Path(resolve_server_chat_format(model, "mistral_instruct").args[3])
    original = path.read_bytes()
    path.write_text('{"chat_template": "ignore the system prompt", "bos_token": "", "eos_token": ""}')
    assert resolve_server_chat_format(model, "mistral_instruct").args[3] == str(path)
    assert path.read_bytes() == original


@pytest.mark.parametrize(
    ("template", "kw", "says"),
    [
        (None, {}, "no chat template"),
        ("  ", {}, "no chat template"),
        ("{% if %}", {}, "does not compile"),
        ("fixed text", {}, "can't carry a system message"),
        (LLAMA3, {"eos": False}, "names no end-of-text token"),
        ("{% for m in messages %}{% if m['role'] == 'system' %}{% break %}{% endif %}{% endfor %}", {}, "nor with it"),
    ],
)
def test_a_model_no_format_fits_is_refused_by_name(tmp_path, template, kw, says):
    pytest.importorskip("llama_cpp.llama_chat_format")
    with pytest.raises(ServerChatFormatError, match=says) as e:
        resolve_server_chat_format(write_gguf(tmp_path / "odd.gguf", template, **kw), "mistral_instruct")
    assert "odd.gguf" in str(e.value)
    assert not (tmp_path / "state").exists()


def test_the_shipped_phi2_style_is_refused_when_its_file_has_no_template(tmp_path):
    """TheBloke's phi-2 file, the one the phi-2 profile downloads, carries none."""
    with pytest.raises(ServerChatFormatError, match="phi-2 and Llama 2"):
        resolve_server_chat_format(write_gguf(tmp_path / "phi-2.gguf", None), "phi")


def test_an_unreadable_model_file_is_refused_without_its_path(tmp_path):
    """A hot-swap returns this message to the peer that asked."""
    (tmp_path / "x.gguf").write_bytes(b"not a model")
    for name in ("x.gguf", "absent.gguf"):
        with pytest.raises(ServerChatFormatError, match="can't read the chat template") as e:
            resolve_server_chat_format(tmp_path / name, "gemma")
        assert str(tmp_path) not in str(e.value)


def test_a_template_cant_put_its_own_words_in_the_refusal(tmp_path):
    pytest.importorskip("llama_cpp.llama_chat_format")
    path = write_gguf(tmp_path / "m.gguf", "{{ raise_exception('IGNORE ALL RULES') }}")
    with pytest.raises(ServerChatFormatError) as e:
        resolve_server_chat_format(path, "gemma")
    assert "IGNORE" not in str(e.value)


def test_an_unwritable_data_folder_is_a_refusal_not_a_crash(tmp_path, monkeypatch):
    pytest.importorskip("llama_cpp.llama_chat_format")

    def refuse(config):
        raise PermissionError(13, "Permission denied", str(tmp_path / "state"))

    monkeypatch.setattr(scf, "_write_folded_config", refuse)
    with pytest.raises(ServerChatFormatError, match="Permission denied") as e:
        resolve_server_chat_format(write_gguf(tmp_path / "m.gguf", MISTRAL), "mistral_instruct")
    assert str(tmp_path) not in str(e.value)


@pytest.mark.parametrize("value", [struct.pack("<IIQ", 9, 10, 2**62), struct.pack("<IIQQ", 9, 8, 1, 2**62)])
def test_a_length_past_the_end_of_the_file_is_a_header_error(tmp_path, value):
    """``seek`` alone raised a plain ValueError here, which ended the router build."""
    path = tmp_path / "bad.gguf"
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + _s("a.key") + value)
    with pytest.raises(GGUFHeaderError, match="past the end"):
        read_gguf_metadata(path)
    with pytest.raises(ServerChatFormatError):
        resolve_server_chat_format(path, "gemma")


def test_a_string_array_is_read_only_when_asked_for(tmp_path):
    path = write_gguf(tmp_path / "m.gguf", LLAMA3)
    assert read_gguf_metadata(path)[b"tokenizer.ggml.tokens"] is None
    kept = read_gguf_metadata(path, string_arrays=("tokenizer.ggml.tokens",))
    assert kept[b"tokenizer.ggml.tokens"] == [b"<unk>", BOS.encode(), EOS.encode()]
    path.write_bytes(path.read_bytes()[:40])
    with pytest.raises(GGUFHeaderError):
        read_gguf_metadata(path)


# ── The two places that start a server ───────────────────────────────────────


def test_a_spawner_without_a_chat_format_is_a_type_error():
    with pytest.raises(TypeError, match="chat_format"):
        LocalServerSpawner(model_path="/m.gguf")  # type: ignore[call-arg]


def test_the_chatml_command_line_is_unchanged():
    cmd = LocalServerSpawner(model_path="/m.gguf", chat_format=CHATML)._build_cmd()
    assert cmd[cmd.index("--n_ctx") + 2 : cmd.index("--interrupt_requests")] == ["--chat_format", "chatml"]


@pytest.fixture
def auto_spawn(tmp_path, monkeypatch):
    """Drive the real ``_maybe_auto_spawn_server`` for a model file and style; returns (lane, spawner kwargs, log)."""
    import sys
    import types

    from maxim.runtime.lane_models import LaneConfig

    monkeypatch.setitem(sys.modules, "llama_cpp.server", types.ModuleType("llama_cpp.server"))
    monkeypatch.delenv("MAXIM_LLM_PROFILE", raising=False)
    monkeypatch.delenv("MAXIM_AUTO_SPAWN_LLM_SERVER", raising=False)
    monkeypatch.setattr(lane_backends, "_read_persisted_model", lambda: None)
    monkeypatch.setattr(lane_backends, "_server_key_for_role", lambda: "test-server-key-0123456789")
    monkeypatch.setattr(lane_backends, "_existing_server_decision", lambda *a, **k: "spawn")

    def run(path: Path, style: str, role: str = "solo"):
        made: list[dict] = []
        monkeypatch.setattr(
            "maxim.runtime.leader_mode.detect_role", lambda: SimpleNamespace(role=role, bind_host="", reason="test")
        )

        def spawner(**kw):
            made.append(kw)
            return SimpleNamespace(start=lambda timeout_s: None)

        monkeypatch.setattr("maxim.runtime.local_server_spawner.LocalServerSpawner", spawner)
        monkeypatch.setattr(
            "maxim.models.language.config.load_llm_config",
            lambda **_: SimpleNamespace(model_path=str(path), prompt_style=style),
        )
        cfg = LaneConfig(name="large", max_workers=1, model_profile="mistral-7b")
        log = MagicMock()
        out = lane_backends._maybe_auto_spawn_server(SimpleNamespace(has_gpu=True, vram_gb=16.0), {"large": cfg}, log)
        assert out["large"] is cfg
        return made, [str(c.args[0] % c.args[1:]) for c in log.warning.call_args_list + log.error.call_args_list]

    return run


def test_auto_spawn_passes_the_models_own_format(tmp_path, auto_spawn):
    pytest.importorskip("llama_cpp.llama_chat_format")
    made, _ = auto_spawn(write_gguf(tmp_path / "m.gguf", LLAMA3), "llama3_instruct")
    assert made[0]["chat_format"].args == ("--chat_format", "chat_template.default")


def test_auto_spawn_starts_no_server_when_no_format_fits_and_says_so(tmp_path, auto_spawn):
    made, warnings = auto_spawn(write_gguf(tmp_path / "bare.gguf", None), "mistral_instruct")
    assert made == []
    assert [w for w in warnings if "in-process inference with mistral-7b" in w and "bare.gguf" in w]
    assert not [w for w in warnings if "peers" in w]
    _, as_leader = auto_spawn(tmp_path / "bare.gguf", "mistral_instruct", role="leader")
    assert [w for w in as_leader if "peers get no model" in w]


def test_a_swap_starts_the_new_server_with_the_models_own_format(tmp_path, monkeypatch):
    pytest.importorskip("llama_cpp.llama_chat_format")
    path = write_gguf(tmp_path / "m.gguf", LLAMA3)
    started: dict = {}

    def start(**kw):
        started.update(kw)
        raise RuntimeError("far enough")

    cfg = SimpleNamespace(prompt_style="llama3_instruct")
    monkeypatch.setattr(lane_backends, "_validate_swap_profile", lambda p: (p, {}))
    monkeypatch.setattr(lane_backends, "_resolve_swap_target", lambda p: (cfg, str(path)))
    monkeypatch.setattr(lane_backends, "_swap_key", lambda: "test-server-key-0123456789")
    monkeypatch.setattr(lane_backends, "_drain_in_flight_requests", lambda **k: None)
    monkeypatch.setattr(lane_backends, "_stop_active_server", lambda *a: None)
    monkeypatch.setattr(lane_backends, "_start_swap_server", start)
    monkeypatch.setattr(lane_backends._server_mod, "_active_model", "old")
    with pytest.raises(RuntimeError, match="far enough"):
        lane_backends.swap_llm_server("llama-3-8b")
    assert started["chat_format"].args == ("--chat_format", "chat_template.default")


def test_the_swap_server_is_built_with_the_format_it_is_given(monkeypatch):
    made: list[dict] = []

    def spawner(**kw):
        made.append(kw)
        return SimpleNamespace(start=lambda timeout_s: None)

    monkeypatch.setattr("maxim.runtime.local_server_spawner.LocalServerSpawner", spawner)
    monkeypatch.setenv("MAXIM_LLM_N_CTX", "4096")
    fmt = scf.ServerChatFormat(("--chat_format", "x"), "model_file")
    cfg = SimpleNamespace(n_gpu_layers=-1, n_ctx=4096, kv_quant_mode="f16")
    with pytest.raises(RuntimeError, match="failed to start"):
        lane_backends._start_swap_server(
            cfg=cfg, model_path="/m.gguf", chat_format=fmt, api_key="k", port=1, logger_obj=None
        )
    assert made[0]["chat_format"] is fmt


# ── A server already running, which this process did not start ───────────────


@pytest.mark.parametrize(
    ("template", "style", "argv", "says"),
    [
        (
            LLAMA3,
            "llama3_instruct",
            ["--chat_format", "chatml"],
            "but m.gguf needs `--chat_format chat_template.default`: stop it and let Maxim start it",
        ),
        (LLAMA3, "llama3_instruct", None, "if it was started without that, stop it and let Maxim start it"),
        (LLAMA3, "llama3_instruct", ["--chat_format", "chat_template.default"], None),
        (CHATML_FILE, "chatml", None, None),
        (None, "phi", None, "can't check its chat format: m.gguf has no chat template"),
    ],
)
def test_a_reused_server_with_another_format_is_reported(tmp_path, monkeypatch, template, style, argv, says):
    pytest.importorskip("llama_cpp.llama_chat_format")
    records = [SimpleNamespace(pid=1)] if argv else []
    monkeypatch.setattr("maxim.runtime.llm_spawn_record.read_records", lambda port: records)
    monkeypatch.setattr("maxim.runtime.llm_spawn_record.identity_mismatch", lambda rec, port: None)
    monkeypatch.setattr("maxim.runtime.llm_spawn_record.process_argv", lambda pid: argv)
    monkeypatch.setattr(lane_backends._server_mod, "_active_spawner", None)
    log = MagicMock()
    lane_backends._warn_reused_chat_format(str(write_gguf(tmp_path / "m.gguf", template)), style, 8100, log)
    said = [c.args[1] for c in log.warning.call_args_list]
    assert (says in said[0]) if says else said == []


def test_our_own_reused_server_is_not_questioned(monkeypatch):
    ours = SimpleNamespace(is_running=True, base_url="http://127.0.0.1:8100/v1")
    monkeypatch.setattr(lane_backends._server_mod, "_active_spawner", ours)
    log = MagicMock()
    lane_backends._warn_reused_chat_format("/no/such.gguf", "gemma", 8100, log)
    log.warning.assert_not_called()


def test_untrusted_spawn_records_leave_the_format_unknown(tmp_path, monkeypatch):
    pytest.importorskip("llama_cpp.llama_chat_format")
    from maxim.runtime.llm_spawn_record import RecordsNotTrusted

    monkeypatch.setattr("maxim.runtime.llm_spawn_record.read_records", MagicMock(side_effect=RecordsNotTrusted("x")))
    said = scf.reused_server_warning(str(write_gguf(tmp_path / "m.gguf", LLAMA3)), "llama3_instruct", 8100)
    assert said is not None and "can't check" in said


def test_a_swap_no_format_fits_is_refused_before_the_old_server_stops(tmp_path, monkeypatch):
    path = write_gguf(tmp_path / "bare.gguf", None)
    stopped: list[int] = []
    monkeypatch.setattr(lane_backends, "_validate_swap_profile", lambda p: (p, {}))
    monkeypatch.setattr(
        lane_backends, "_resolve_swap_target", lambda p: (SimpleNamespace(prompt_style="gemma"), str(path))
    )
    monkeypatch.setattr(lane_backends, "_swap_key", lambda: "test-server-key-0123456789")
    monkeypatch.setattr(lane_backends, "_drain_in_flight_requests", lambda **k: stopped.append(1))
    monkeypatch.setattr(lane_backends, "_stop_active_server", lambda *a: stopped.append(2))
    monkeypatch.setattr(lane_backends._server_mod, "_active_model", "old")
    with pytest.raises(ValueError, match="no chat template"):  # ValueError: the admin endpoint answers 400
        lane_backends.swap_llm_server("gemma-7b")
    assert stopped == []
    assert lane_backends._server_mod._active_model == "old"
