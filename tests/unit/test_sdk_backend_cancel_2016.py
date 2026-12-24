"""#2016: a cancel reaches the SDK backends' transport, and the backend call ends on it.

#1902 gave both SDK clients the deadline backend, so a cancelled read raises within a 0.25 s slice. The layer above
lost it: the cancel is typed as an httpcore timeout, each SDK retried it with its own backoff (its default
``max_retries=2``), and ``_AnthropicBackend``'s loop neither checked the cancel nor woke on it in its backoff.
Measured at ``f5c40b379``: OpenAI returned 1.2-1.6 s after the cancel, Anthropic 5.5-5.7 s.

The guard is the shipped path: each backend through ``complete_with_usage`` against a loopback server that holds
its reply, over http and https, with the cancel set while the read is blocked. The call must end within
``_LIMIT_S`` of the cancel and the server must see ONE request.
"""

from __future__ import annotations

import contextvars
import datetime
import ipaddress
import socket
import ssl
import threading
import time
import types
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from maxim.models.language.config import LLMConfig
from maxim.utils.cancellation import reset_cancel_event, set_cancel_event

_LIMIT_S = 0.6  # two read slices plus scheduling slack; before the fix the fastest route took 1.2 s
_HOLD_S = 6.0  # the server's hold: longer than any pre-fix route, so a late return is measured, not a reply


def _self_signed(tmp: Path) -> tuple[Path, Path]:
    """A certificate for 127.0.0.1 (IP SAN), written as cert + key PEM files."""
    pytest.importorskip("cryptography")
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "127.0.0.1")])
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(hours=1))
        .add_extension(x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]), False)
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .sign(key, hashes.SHA256())
    )
    cert_path, key_path = tmp / "cert.pem", tmp / "key.pem"
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    key_path.write_bytes(
        key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    )
    return cert_path, key_path


class _HoldingServer:
    """Loopback server: counts each request it reads, then holds the connection open without replying."""

    def __init__(self, tls: ssl.SSLContext | None) -> None:
        self.requests = 0
        self.seen = threading.Event()
        self._tls = tls
        self._stop = threading.Event()
        self._sock = socket.socket()
        self._sock.bind(("127.0.0.1", 0))
        self._sock.listen(8)
        self._sock.settimeout(0.2)
        self.port = self._sock.getsockname()[1]
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except OSError:
                continue
            threading.Thread(target=self._one, args=(conn,), daemon=True).start()

    def _one(self, conn: socket.socket) -> None:
        conn.settimeout(5.0)
        try:
            if self._tls is not None:
                conn = self._tls.wrap_socket(conn, server_side=True)
            if not conn.recv(65536):
                return
            self.requests += 1
            self.seen.set()
            self._stop.wait(_HOLD_S)
        except (OSError, ssl.SSLError):
            pass
        finally:
            conn.close()

    def close(self) -> None:
        self._stop.set()
        self._sock.close()


@pytest.fixture(params=["http", "https"])
def holding_server(request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    """The server's base URL; for https the client trusts its certificate through ``SSL_CERT_FILE``."""
    tls = None
    if request.param == "https":
        cert, key = _self_signed(tmp_path)
        tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        tls.load_cert_chain(cert, key)
        monkeypatch.setenv("SSL_CERT_FILE", str(cert))
    server = _HoldingServer(tls)
    request.node.server = server
    try:
        yield f"{request.param}://127.0.0.1:{server.port}"
    finally:
        server.close()


def _backend(provider: str, base_url: str, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setenv("TEST_2016_KEY", "k")
    for var in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(var, raising=False)
    entry = {
        "type": provider,
        "api_key_env": "TEST_2016_KEY",
        "base_url": base_url if provider == "anthropic" else f"{base_url}/v1",
        "model": "m",
        "allow_local_endpoints": True,
    }
    cfg = LLMConfig(providers={"p": entry})
    if provider == "openai":
        pytest.importorskip("openai")
        from maxim.models.language.openai_backend import _OpenAIBackend

        return _OpenAIBackend(cfg, provider_key="p")
    pytest.importorskip("anthropic")
    from maxim.models.language.anthropic_backend import _AnthropicBackend

    return _AnthropicBackend(cfg, provider_key="p")


@pytest.mark.xfail(strict=True, reason="#2016: red until the SDK backends honour a cancel")
@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_a_cancelled_backend_call_ends_within_a_slice_and_sends_once(
    provider: str, holding_server: str, request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    server: _HoldingServer = request.node.server
    backend = _backend(provider, holding_server, monkeypatch)
    event, outcome = threading.Event(), []
    token = set_cancel_event(event)
    try:
        ctx = contextvars.copy_context()
    finally:
        reset_cancel_event(token)

    def _call() -> None:
        outcome.append(backend.complete_with_usage(system="s", user="u", max_tokens=8, temperature=0.0))

    t = threading.Thread(target=ctx.run, args=(_call,), daemon=True)
    try:
        t.start()
        assert server.seen.wait(10.0), "the request never reached the server: the probe measures nothing"
        time.sleep(0.3)  # the read is now blocked on the held reply
        cancelled_at = time.monotonic()
        event.set()
        t.join(_HOLD_S + 5.0)
        took = time.monotonic() - cancelled_at
        assert not t.is_alive(), f"{provider}: the call did not end on the cancel"
        assert took < _LIMIT_S, f"{provider} over {holding_server[:5]}: returned {took:.2f} s after the cancel"
        assert outcome and outcome[0].content == ""
        time.sleep(0.3)
        assert server.requests == 1, f"{provider}: the cancelled call reached the server {server.requests} times"
    finally:
        event.set()
        backend.unload()


@pytest.mark.xfail(strict=True, reason="#2016: red until the SDK backends honour a cancel")
@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_both_sdk_clients_are_built_with_no_retries_of_their_own(provider: str, monkeypatch) -> None:
    """The retry policy is the backend loop's (gateway, capacity, the cancel check); the SDK's hidden budget is 0, so a
    cancel the transport raised as a timeout is never re-sent by the SDK."""
    seen: list[dict[str, Any]] = []

    class _FakeSDK:
        def __init__(self, **kwargs: Any) -> None:
            seen.append(kwargs)

    monkeypatch.setenv("TEST_2016_KEY", "k")
    entry = {"type": provider, "api_key_env": "TEST_2016_KEY"}
    if provider == "openai":
        from maxim.models.language import openai_backend as mod

        monkeypatch.setattr(mod, "require_optional_dependency", lambda *a, **k: types.SimpleNamespace(OpenAI=_FakeSDK))
        backend = mod._OpenAIBackend(LLMConfig(providers={"p": entry}), provider_key="p")
    else:
        from maxim.models.language import anthropic_backend as mod

        monkeypatch.setattr(
            mod, "require_optional_dependency", lambda *a, **k: types.SimpleNamespace(Anthropic=_FakeSDK)
        )
        backend = mod._AnthropicBackend(LLMConfig(providers={"p": entry}), provider_key="p")
    try:
        assert backend._ensure_client() is not None
        assert seen[0].get("max_retries") == 0
    finally:
        backend.unload()
