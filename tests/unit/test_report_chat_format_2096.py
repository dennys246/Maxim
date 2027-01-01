"""#2096: a sim report names the chat format each served call was prompted in, and where that format came from."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from maxim.models.language import call_accounting as CA
from maxim.models.language.config import LLMConfig
from maxim.models.language.prompt_formats import _build_prompt
from maxim.models.language.router import LLMRouter
from maxim.runtime.local_server_spawner import LocalServerSpawner
from maxim.runtime.server_chat_format import CHATML, ServerChatFormat
from maxim.simulation import serving_provenance as SP

OWN = ServerChatFormat(args=("--chat_format", "chat_template.default"), source="model_file")
FOLDED = ServerChatFormat(
    args=("--chat_format", "hf-tokenizer-config", "--hf_tokenizer_config_path", "/home/someone/.maxim/util/ab12.json"),
    source="model_file_folded",
)
ROOT = "http://127.0.0.1:8100"


class _InProcess:
    """A backend the router formats the prompt for, as the in-process llama and transformers backends are."""

    requires_prompt_formatting = True

    def __init__(self, **cfg) -> None:
        self.cfg = LLMConfig(**cfg)
        self.prompts: list[str] = []

    def complete(self, prompt, **_kw):
        self.prompts.append(prompt)
        return "ok"


def _served(backend) -> CA.ServedCall:
    served = LLMRouter(LLMConfig(enabled=True))._served_call_for("p", "m", backend, 0.3)
    assert served is not None
    return served


@pytest.mark.parametrize(
    ("cfg", "expected"),
    [
        ({"prompt_style": "llama3_instruct"}, ("llama3_instruct", "profile")),
        ({"prompt_style": " Llama3-Instruct "}, ("llama3_instruct", "profile")),
        ({"prompt_style": "mistral_instruct", "prompt_style_omitted": True}, ("mistral_instruct", "default")),
    ],
)
def test_a_prompt_maxim_wrote_is_stamped_with_its_style(cfg, expected) -> None:
    served = _served(_InProcess(**cfg))
    assert (served.chat_format, served.chat_format_source) == expected


def test_a_dispatch_stamps_the_style_of_the_prompt_the_backend_got() -> None:
    provider = {"type": "llama_cpp", "model": "m"}
    router = LLMRouter(LLMConfig(enabled=True, prompt_style="chatml", providers={"p": provider}))
    router._backends["p"] = backend = _InProcess(prompt_style="gemma")  # not the session's style
    before = CA.snapshot()
    assert router._complete_text("S", "U", temperature=0.3, max_tokens=8)[0] == "ok"
    window, _ = CA.delta(before, CA.snapshot())
    (key,) = window[router.call_serial]["entries"]
    entry = CA.entry_dict(key, 1)
    assert (entry["chat_format"], entry["chat_format_source"]) == ("gemma", "profile")
    assert backend.prompts == [_build_prompt(backend.cfg, "S", "U")]


def test_a_backend_that_formats_for_itself_is_unknown() -> None:
    served = _served(SimpleNamespace(requires_prompt_formatting=False, cfg=LLMConfig(prompt_style="chatml")))
    assert (served.chat_format, served.chat_format_source) == (None, "unknown")


@pytest.mark.parametrize(
    ("fmt", "name"),
    [(CHATML, "chatml"), (OWN, "chat_template.default"), (FOLDED, "hf-tokenizer-config:ab12")],
)
def test_a_server_format_names_itself_without_a_path(fmt, name) -> None:
    assert fmt.name == name  # the folded path holds the user's home folder
    assert fmt.source in CA.CHAT_FORMAT_SOURCES


def _peer(**over) -> dict:
    return {"backend_kind": "peer", "endpoint": f"{ROOT}/v1", "served_id": "/m/m.gguf", "model": "m",
            "chat_format": None, "chat_format_source": "unknown", **over}  # fmt: skip


def test_a_server_maxim_started_is_stamped_from_its_launch(tmp_path, monkeypatch) -> None:
    from maxim.runtime import llm_server

    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(b"w")
    spawner = LocalServerSpawner(model_path=str(gguf), chat_format=OWN, port=8100)
    monkeypatch.setattr(llm_server, "active_spawner", lambda: spawner)
    monkeypatch.setattr(llm_server, "active_spawner_digest_info", lambda: None)
    owned, _changed = SP._owned_identity(spawner)
    entry = _peer(served_id=str(gguf))
    assert SP._join_identity(entry, owned, {}) is None
    assert (entry["chat_format"], entry["chat_format_source"]) == ("chat_template.default", "model_file")
    cmd = spawner._build_cmd()
    assert cmd[cmd.index("--chat_format") + 1] == entry["chat_format"]


def test_a_server_maxim_did_not_start_stays_unknown() -> None:
    owned = {"root": ROOT, "model_path": "/m/m.gguf", "identity": "a" * 64, "identity_source": "local_file",
             "kv_quant": "f16", "chat_format": "chatml", "chat_format_source": "profile"}  # fmt: skip
    elsewhere = _peer(endpoint="http://127.0.0.2:8100/v1")
    another_file = _peer(served_id="other.gguf")  # at the owned server's address, but not proven to be its file
    for entry in (elsewhere, another_file):
        SP._join_identity(entry, owned, {})
        assert (entry["chat_format"], entry["chat_format_source"]) == (None, "unknown")


@pytest.mark.parametrize("second", [("gemma", "profile"), ("chatml", "default")])
def test_one_model_prompted_in_two_formats_is_not_one_model(second) -> None:
    same = {"identity": "a" * 64, "identity_source": "local_file", "model": "m", "served_id": ""}
    counts = {"started": 2, "success": 2, "exhausted": 0, "budget_reject": 0, "raised": 0}

    def refusals(*formats):
        entries = [{**same, "n": 1, "chat_format": f, "chat_format_source": s} for f, s in formats]
        ids = [{"role": "aut", "agent_id": "sim_aut", "counts": counts}]
        return SP._call_refusals({"1": {"entries": entries, "counts": counts, "identities": ids}}, 1, "sim_aut")

    assert refusals(("chatml", "profile"), ("chatml", "profile")) == set()
    assert refusals(("chatml", "profile"), second) == {SP.AttributionRefusal.MULTIPLE_AUT_IDENTITIES}
