"""An SDK client for a local server never leaves that server's origin (``utils/http.py::_keep_to_origin``).

Real loopback servers stand in for the model server and for the proxy; both record every body they are given.
"""

from __future__ import annotations

import http.server
import socket
import threading
from typing import Any, Iterator

import httpx
import pytest

from maxim.utils import http as mhttp
from maxim.utils.net import names_private_endpoint

BODY = b"text no cloud model may see"


class _Recorder(http.server.ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, status: int = 200) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.status = status
        self.location = ""
        self.seen: list[tuple[str, bytes]] = []
        threading.Thread(target=self.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()


class _Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args: object) -> None:
        pass

    def do_POST(self) -> None:
        server = self.server
        assert isinstance(server, _Recorder)
        server.seen.append((self.path, self.rfile.read(int(self.headers.get("Content-Length") or 0))))
        redirect = bool(server.location) and self.path == "/v1"
        self.send_response(server.status if redirect else 200)
        if redirect:
            self.send_header("Location", server.location)
        self.send_header("Content-Length", "0")
        self.end_headers()


@pytest.fixture
def servers() -> Iterator[tuple[_Recorder, _Recorder]]:
    model, proxy = _Recorder(307), _Recorder()
    yield model, proxy
    for server in (model, proxy):
        server.shutdown()
        server.server_close()


def _settings(monkeypatch: pytest.MonkeyPatch, proxies: dict[str, str]) -> None:
    monkeypatch.setattr("httpx._utils.getproxies", lambda: dict(proxies))
    monkeypatch.setattr(mhttp, "_sdk_client_proxy_maps", set())


def _url(server: _Recorder, path: str = "/v1") -> str:
    return f"http://127.0.0.1:{server.server_port}{path}"


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
@pytest.mark.parametrize("policy", ["private", "any"])
def test_a_proxy_never_gets_what_a_local_server_redirects(servers, monkeypatch, policy: Any, status: int) -> None:
    model, proxy = servers
    model.status, model.location = status, "http://198.51.100.7/elsewhere"
    _settings(monkeypatch, {"http": _url(proxy, ""), "https": _url(proxy, "")})
    with mhttp.address_checked_client(policy, timeout=3, base_url=_url(model)) as client:
        with pytest.raises(mhttp.OffOriginRefused, match="198.51.100.7"):
            client.post(_url(model), content=BODY)
    assert model.seen == [("/v1", BODY)]
    assert proxy.seen == []


@pytest.mark.parametrize("strict", [False, True])
def test_a_client_that_checks_no_address_keeps_to_the_origin(servers, monkeypatch, strict: bool) -> None:
    """An "any" client (an https:// server)."""
    model, _ = servers
    model.location = "http://10.0.0.5:9/elsewhere"
    _settings(monkeypatch, {})
    with mhttp.address_checked_client("any", timeout=3, base_url=_url(model), strict=strict) as client:
        with pytest.raises(mhttp.OffOriginRefused):
            client.post(_url(model), content=BODY)


def test_a_redirect_within_the_origin_is_followed(servers, monkeypatch) -> None:
    model, proxy = servers
    _settings(monkeypatch, {"http": _url(proxy, "")})
    for location in ("/v1/", _url(model, "/v1/")):
        model.location, model.seen = location, []
        with mhttp.address_checked_client("private", timeout=3, base_url=_url(model)) as client:
            assert client.post(_url(model), content=BODY).status_code == 200
        assert model.seen == [("/v1", BODY), ("/v1/", BODY)]
    assert proxy.seen == []


def test_another_port_on_this_machine_is_refused(servers, monkeypatch) -> None:
    model, other = servers
    model.location = _url(other)
    _settings(monkeypatch, {})
    with mhttp.address_checked_client("private", timeout=3, base_url=_url(model)) as client:
        with pytest.raises(mhttp.OffOriginRefused, match="set base_url to the server's final URL"):
            client.post(_url(model), content=BODY)
    assert other.seen == []


def _chain(policy: Any, base_url: str | None, targets: list[str], *, strict: bool = False) -> list[str]:
    """Follow ``targets`` as redirects through the real client, with no DNS and no connection: what each hop sent to."""
    sent: list[str] = []

    def answer(request: httpx.Request) -> httpx.Response:
        sent.append(str(request.url))
        left = targets[len(sent) - 1 :]
        return httpx.Response(307, headers={"Location": left[0]}) if left else httpx.Response(200)

    with mhttp.address_checked_client(policy, timeout=1, base_url=base_url, strict=strict) as client:
        client._transport = httpx.MockTransport(answer)
        client._mounts = {}
        try:
            client.post(base_url or "https://api.example.com/v1", content=BODY)
        except mhttp.OffOriginRefused:
            sent.append("refused")
    return sent


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize(
    ("start", "target", "followed"),
    [
        ("https://10.0.0.5/v1", "http://public.example/x", False),
        ("https://10.0.0.5/v1", "https://public.example/x", False),
        ("https://127.0.0.1/v1", "https://localhost/v1", False),
        ("http://10.0.0.5/v1", "http://10.0.0.6/v1", False),
        ("http://box.local/v1", "https://box.local/v1", False),  # http -> https: configure the final URL
        ("http://10.0.0.5/v1", "http://10.0.0.5:8080/v1", False),
        ("http://box.local/v1", "http://BOX.local:80/v1/", True),  # the same origin, spelled differently
        ("https://10.0.0.5:8443/v1", "https://10.0.0.5:8443/v1/", True),
    ],
)
def test_only_the_configured_origin_is_reached(start, target, followed, strict, monkeypatch) -> None:
    _settings(monkeypatch, {})
    policy = "any" if start.startswith("https") else "private"
    sent = _chain(policy, start, [target], strict=strict)
    assert len(sent) == 2 and (sent[1] != "refused") is followed


def test_a_target_that_cannot_be_shown_is_refused_with_a_readable_reason(monkeypatch) -> None:
    _settings(monkeypatch, {})
    with mhttp.address_checked_client("any", timeout=1, base_url="https://10.0.0.5/v1") as client:
        client._transport = httpx.MockTransport(lambda _: httpx.Response(307, headers={"Location": "ftp://box/x"}))
        client._mounts = {}
        with pytest.raises(mhttp.OffOriginRefused, match="redirected to an address that cannot be shown"):
            client.post("https://10.0.0.5/v1", content=BODY)


def test_a_later_hop_is_judged_on_the_configured_server_too(monkeypatch) -> None:
    _settings(monkeypatch, {})
    base = "http://10.0.0.5/v1"
    assert _chain("private", base, [base + "/", "http://10.0.0.6/v1"]) == [base, base + "/", "refused"]


def test_a_cloud_vendor_still_redirects(monkeypatch) -> None:
    """No base_url (the SDK's own default host), and a configured server that may not be local (policy "public")."""
    _settings(monkeypatch, {})
    eu = "https://eu.example.com/v1"
    assert _chain("any", None, [eu]) == ["https://api.example.com/v1", eu]
    assert _chain("public", "https://gateway.example.com/v1", [eu]) == ["https://gateway.example.com/v1", eu]


@pytest.mark.parametrize(
    "url", ["https://[::1", "https://10.0.0.5]/v1", "ftp://10.0.0.5/v1", "10.0.0.5:8000/v1", "file:///etc"]
)
@pytest.mark.parametrize("strict", [False, True])
def test_a_url_that_cannot_be_judged_is_not_private(url, strict) -> None:
    assert names_private_endpoint(url, strict=strict) is False


@pytest.mark.parametrize(("allow_local", "held"), [(False, False), (True, True)])
def test_a_vendor_gateway_is_held_only_when_flagged_local(monkeypatch, allow_local: bool, held: bool) -> None:
    """Through the real backend: a cloud vendor with its own ``https://`` base_url and no ``allow_local_endpoints``
    follows redirects as before."""
    pytest.importorskip("openai")
    from maxim.models.language.config import LLMConfig
    from maxim.models.language.openai_backend import _OpenAIBackend

    _settings(monkeypatch, {})
    monkeypatch.setattr(socket, "getaddrinfo", lambda h, p, *a, **k: [(socket.AF_INET, 1, 6, "", ("93.184.216.34", p))])
    entry: dict[str, Any] = {"type": "openai", "api_key": "k", "model": "m", "base_url": "https://gateway.example/v1"}
    if allow_local:
        entry["allow_local_endpoints"] = True
    backend = _OpenAIBackend(LLMConfig(enabled=True, providers={"vendor": entry}), provider_key="vendor")
    assert backend._ensure_client() is not None
    http_client = backend._checked_http_client
    sent: list[str] = []

    def answer(request: httpx.Request) -> httpx.Response:
        sent.append(request.url.host)
        moved = {"Location": "https://eu.example/v1"} if len(sent) == 1 else None
        return httpx.Response(307 if moved else 200, headers=moved)

    http_client._transport, http_client._mounts = httpx.MockTransport(answer), {}
    if held:
        with pytest.raises(mhttp.OffOriginRefused):
            http_client.post(entry["base_url"], content=BODY)
    else:
        assert http_client.post(entry["base_url"], content=BODY).status_code == 200
    assert sent == (["gateway.example"] if held else ["gateway.example", "eu.example"])


def test_the_openai_sdk_reports_the_refusal(servers, monkeypatch) -> None:
    """Through the real SDK: nothing leaves, and the backend's reader finds the reason in the cause chain."""
    openai = pytest.importorskip("openai")
    model, proxy = servers
    model.location = "http://198.51.100.7/elsewhere"
    _settings(monkeypatch, {"http": _url(proxy, "")})
    base = f"http://127.0.0.1:{model.server_port}"
    with mhttp.address_checked_client("private", timeout=3, base_url=base) as http_client:
        client = openai.OpenAI(api_key="k", base_url=base, http_client=http_client, max_retries=0)
        with pytest.raises(openai.APIConnectionError) as caught:
            client.post("/v1", cast_to=object, body={"prompt": "secret"})
    assert "198.51.100.7" in (mhttp.address_refusal(caught.value) or "")
    assert len(model.seen) == 1 and proxy.seen == []


@pytest.mark.parametrize("stream", [False, True])
def test_the_anthropic_backend_says_why_and_does_not_retry(servers, monkeypatch, stream: bool) -> None:
    """Through the real backend and SDK: one warning names the target and the fix, and the backend's own loop stops."""
    pytest.importorskip("anthropic")
    from maxim.models.language import anthropic_backend
    from maxim.models.language.config import LLMConfig

    model, proxy = servers
    _settings(monkeypatch, {"http": _url(proxy, "")})
    base = f"http://127.0.0.1:{model.server_port}"
    entry = {"type": "anthropic", "api_key": "k", "model": "m", "base_url": base, "allow_local_endpoints": True}
    backend = anthropic_backend._AnthropicBackend(LLMConfig(enabled=True, providers={"box": entry}), provider_key="box")
    said: list[str] = []
    monkeypatch.setattr(anthropic_backend, "warn", lambda message, *args: said.append(message % args))
    client = backend._ensure_client()
    refusal = mhttp.OffOriginRefused("refused: redirected to http://198.51.100.7; set base_url to the final URL")
    calls: list[int] = []

    def answer(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        raise refusal

    client._client._transport, client._client._mounts = httpx.MockTransport(answer), {}
    client.max_retries = 0
    reply = backend.complete_with_usage(system="s", user="u", max_tokens=5, temperature=0.0, stream=stream)
    assert reply.content == ""
    assert len(calls) == 1
    assert any("198.51.100.7" in line and "set base_url" in line for line in said)
