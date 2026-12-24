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
import logging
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

# One 0.25 s read slice plus slack. Measured on the fix: 0.20 s on every route. Without the cancel-aware backoff the
# Anthropic route takes 0.70 s (its first 0.5 s backoff), and before the fix the fastest route took 1.2 s.
_LIMIT_S = 0.45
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


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_a_cancelled_backend_call_ends_within_a_slice_and_sends_once(
    provider: str,
    holding_server: str,
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Also: an abandoned call is not a failure. It logs no WARNING and emits no error trace (review round 1: the
    cancel the transport raised was classified as a generic error, logged as a failed call or a rate-limit abort)."""
    from maxim.models.language import mesh_trace

    traces: list[str] = []
    monkeypatch.setattr(mesh_trace, "emit_trace", lambda record: traces.append(record.status))
    server: _HoldingServer = request.node.server
    backend = _backend(provider, holding_server, monkeypatch)
    caplog.set_level(logging.INFO)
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
        warnings = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
        assert not warnings, f"{provider}: an abandoned call logged {warnings}"
        assert "error" not in traces, f"{provider}: an abandoned call emitted an error trace"
    finally:
        event.set()
        backend.unload()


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


def _fake_backend(provider: str, monkeypatch: pytest.MonkeyPatch) -> tuple[Any, Any]:
    from unittest.mock import MagicMock

    monkeypatch.setenv("TEST_2016_KEY", "k")
    entry = {"type": provider, "api_key_env": "TEST_2016_KEY", "model": "m"}
    if provider == "openai":
        from maxim.models.language.openai_backend import _OpenAIBackend as cls
    else:
        from maxim.models.language.anthropic_backend import _AnthropicBackend as cls
    backend = cls(LLMConfig(providers={"p": entry}), provider_key="p")
    fake = MagicMock()
    backend._client = fake
    return backend, fake


def _create(provider: str, fake: Any) -> Any:
    return fake.messages.create if provider == "anthropic" else fake.chat.completions.with_raw_response.create


@pytest.mark.parametrize(
    ("provider", "point"),
    [
        ("openai", "before an attempt"),
        ("anthropic", "before an attempt"),
        ("openai", "during a retry backoff"),
        ("anthropic", "during a backoff"),
        ("openai", "during a gateway backoff"),
    ],
)
def test_an_abandon_at_every_cancel_point_is_not_a_failure(
    provider: str, point: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Every point a backend sees its call's own cancel returns at once and logs the abandon at INFO: no SDK call
    after it, no failure WARNING, no error trace (review rounds 1 and 2). A real provider error before it is logged at
    WARNING when it happens (round 3). Before an attempt: the call was abandoned while it waited (the router's lock, a
    prior backoff). In a backoff: a real error came first, then the caller gave up."""
    from maxim.models.language import mesh_trace

    traces: list[str] = []
    monkeypatch.setattr(mesh_trace, "emit_trace", lambda record: traces.append(record.status))
    backend, fake = _fake_backend(provider, monkeypatch)
    create = _create(provider, fake)
    create.side_effect = Exception("Error code: 502 - bad gateway" if "gateway" in point else "Error code: 500 - boom")
    caplog.set_level(logging.INFO)
    event = threading.Event()
    if point == "before an attempt":
        event.set()
    else:
        threading.Timer(0.2, event.set).start()  # inside the first backoff: 0.5 s generic, 5 s gateway
    token = set_cancel_event(event)
    started = time.monotonic()
    try:
        resp = backend.complete_with_usage(system="s", user="u", max_tokens=8, temperature=0.0)
    finally:
        reset_cancel_event(token)
        event.set()
    assert resp.content == ""
    assert time.monotonic() - started < 0.2 + _LIMIT_S
    assert create.call_count == (0 if point == "before an attempt" else 1)
    warned = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    # the provider's error is recorded at WARNING when it happens (review round 3), and nothing else is: the abandon
    # itself is not a failure
    provider_error = [m for m in warned if "call error" in m or "Upstream unavailable" in m]
    assert bool(provider_error) == (point != "before an attempt"), f"{provider} {point}: {warned}"
    failures = [m for m in warned if m not in provider_error]
    assert not failures, f"{provider} {point}: an abandoned call logged {failures}"
    assert "error" not in traces, f"{provider} {point}: an abandoned call emitted an error trace"
    assert any(
        f"abandoned by its caller {point}" in r.getMessage() for r in caplog.records if r.levelno == logging.INFO
    )


def test_retry_after_seconds_reads_the_ms_header_first_then_seconds() -> None:
    from unittest.mock import MagicMock

    from maxim.models.language.cancellation import retry_after_seconds

    def err(headers: dict[str, str]) -> Exception:
        e = Exception("429")
        e.response = MagicMock(headers=headers)  # type: ignore[attr-defined]
        return e

    assert retry_after_seconds(err({"retry-after-ms": "3500", "retry-after": "9"})) == 3.5
    assert retry_after_seconds(err({"retry-after": "12"})) == 12.0
    assert retry_after_seconds(err({"retry-after-ms": "soon", "retry-after": "2"})) == 2.0
    assert retry_after_seconds(err({"retry-after": "Wed, 21 Oct 2026 07:28:00 GMT"})) is None
    assert retry_after_seconds(err({})) is None
    assert retry_after_seconds(Exception("no response")) is None
    for bad in ("-5", "nan", "inf", "1e400"):  # never a negative or non-finite wait (a nan wait never ends)
        assert retry_after_seconds(err({"retry-after": bad})) is None, bad
    assert retry_after_seconds(err({"retry-after-ms": "-1", "retry-after": "2"})) == 2.0
    e = Exception("429")
    e.response = MagicMock(headers=["not", "a", "mapping"])  # type: ignore[attr-defined]
    assert retry_after_seconds(e) is None


@pytest.mark.parametrize(
    ("headers", "waits"),
    [({"retry-after-ms": "3500"}, [3.5, 4.0]), ({"retry-after": "90"}, [60.0, 60.0]), ({}, [2.0, 4.0])],
)
def test_an_openai_rate_limit_backoff_honours_the_servers_retry_after(headers, waits, monkeypatch) -> None:
    """With the SDK retrying nothing, the backend's own 429 backoff reads Retry-After (the SDK did, up to 60 s)."""
    from unittest.mock import MagicMock

    from maxim.models.language import openai_backend as mod

    monkeypatch.setenv("TEST_2016_KEY", "k")
    backend = mod._OpenAIBackend(
        LLMConfig(providers={"p": {"type": "openai", "api_key_env": "TEST_2016_KEY", "model": "m"}}), provider_key="p"
    )
    err = Exception("Error code: 429 - rate limit exceeded")
    err.response = MagicMock(headers=headers)  # type: ignore[attr-defined]
    fake = MagicMock()
    fake.chat.completions.with_raw_response.create.side_effect = err
    backend._client = fake
    seen: list[float] = []
    monkeypatch.setattr(mod, "wait_unless_abandoned", lambda s: seen.append(s) or False)
    assert backend.complete_with_usage(system="s", user="u", max_tokens=8, temperature=0.0).content == ""
    assert seen == waits


def test_a_shutdown_wakes_a_backoff_wait() -> None:
    from maxim.models.language.cancellation import request_shutdown, reset_shutdown, wait_unless_abandoned

    threading.Timer(0.2, request_shutdown).start()
    started = time.monotonic()
    try:
        assert wait_unless_abandoned(20.0) is True
        assert time.monotonic() - started < 1.0
    finally:
        reset_shutdown()


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_a_401_that_coincides_with_the_cancel_still_retires_the_client(provider: str, monkeypatch) -> None:
    """The auth reset runs before the cancel check: a revoked key seen as the caller gives up is not kept for the
    next call (review round 2)."""
    backend, fake = _fake_backend(provider, monkeypatch)
    event = threading.Event()

    def _unauthorized(**_k: Any) -> Any:
        event.set()
        raise Exception("Error code: 401 - invalid x-api-key")

    _create(provider, fake).side_effect = _unauthorized
    token = set_cancel_event(event)
    try:
        assert backend.complete_with_usage(system="s", user="u", max_tokens=8, temperature=0.0).content == ""
    finally:
        reset_cancel_event(token)
    assert backend._client is None


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_a_call_abandoned_during_a_process_stop_logs_as_an_abandon(
    provider: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A process stop sets the shutdown event and every in-flight call's cancel: the loop top checks the cancel first,
    as the backoffs do, so the call logs as an abandon, not as a failed call."""
    from maxim.models.language.cancellation import request_shutdown, reset_shutdown

    backend, fake = _fake_backend(provider, monkeypatch)
    caplog.set_level(logging.INFO)
    event = threading.Event()
    event.set()
    token = set_cancel_event(event)
    request_shutdown()
    try:
        assert backend.complete_with_usage(system="s", user="u", max_tokens=8, temperature=0.0).content == ""
    finally:
        reset_shutdown()
        reset_cancel_event(token)
    assert not _create(provider, fake).called
    assert not [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert any("abandoned by its caller before an attempt" in r.getMessage() for r in caplog.records)


def test_the_anthropic_extra_stays_below_the_httpx2_sdk() -> None:
    """anthropic>=1 depends on httpx2 and refuses the httpx client utils/http.py hands it (the address check and the
    deadline transport this file guards), so no Claude client is built at all: 1.3.6's uncapped extra resolved 2.25.0.
    Bisected: 0.125.0 works, 1.0.0 does not. Lift the cap only with the httpx2 port (#2040), and this test with it."""
    import importlib.metadata
    import tomllib

    from packaging.requirements import Requirement

    root = Path(__file__).resolve().parents[2]
    extras = tomllib.loads((root / "pyproject.toml").read_text())["project"]["optional-dependencies"]
    (spec,) = [Requirement(r).specifier for r in extras["llm-anthropic"] if Requirement(r).name == "anthropic"]
    assert spec.contains("0.125.0") and not spec.contains("1.0.0"), spec
    try:
        installed = importlib.metadata.version("anthropic")
    except importlib.metadata.PackageNotFoundError:
        return  # nothing installed: the declared range is the whole guard
    assert spec.contains(installed), (
        f"anthropic {installed} is outside the declared {spec}: CI tests a range users never get"
    )
