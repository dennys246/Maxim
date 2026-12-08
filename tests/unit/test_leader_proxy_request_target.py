"""The leader proxy parses each request target and its body framing once, before any route or check.

Driven against a real ``start_leader_proxy`` and a recording upstream over raw sockets, so the request line and
headers reach ``http.server`` exactly as sent. Three classes, each proven by deleting its mechanism:

- (a) a target that is not plain origin form (an escape or ``;`` in its path included) is refused before auth,
  and every check matches the one parsed path, so a trailing slash or a query cannot skip context admission;
- (b) the upstream URL is built from its parts, so the upstream sees the parsed path on the configured host;
- (c) a malformed header, ``Transfer-Encoding``, a malformed ``Content-Length`` and an oversized body are refused
  with the connection closed, before any body byte is read, so none is read as a further request.

The raw ``self.path`` has one reader, ``parse_request`` (an AST test pins it).
"""

from __future__ import annotations

import ast
import inspect
import json
import socket
import textwrap
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from maxim.runtime import leader_proxy as lp
from maxim.runtime.leader_proxy import ProxyAuth, start_leader_proxy

KEY = "k" * 40


class _Upstream:
    """A loopback upstream that records each request it is sent and answers 200 with a small JSON body."""

    def __init__(self) -> None:
        seen: list[tuple[str, str, str]] = []
        self.seen = seen

        class _H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def _answer(self) -> None:
                n = int(self.headers.get("Content-Length") or 0)
                if n:
                    self.rfile.read(n)
                seen.append((self.command, self.path, self.headers.get("Host", "")))
                data = b'{"ok": true}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            do_GET = do_POST = _answer  # noqa: N815

            def log_message(self, *args: object) -> None:
                return

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _H)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def proxy(monkeypatch):
    """A keyed proxy in front of a recording upstream. Admission is off unless a test turns it on."""
    monkeypatch.setenv("MAXIM_PROXY_CONTEXT_ADMISSION", "0")
    monkeypatch.setenv("MAXIM_PROXY_RATE_LIMIT_RPM", "0")
    upstream = _Upstream()
    port = _free_port()
    server = start_leader_proxy(
        auth=ProxyAuth.bearer(KEY), bind_host="127.0.0.1", proxy_port=port, upstream_port=upstream.port
    )
    assert server is not None
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
            break
        except OSError:
            time.sleep(0.02)
    yield port, upstream
    server.shutdown()
    server.server_close()
    upstream.close()


def _send(port: int, raw: bytes) -> tuple[bytes, bool]:
    """Send raw bytes on one connection; return everything read and whether the proxy closed the connection."""
    with socket.create_connection(("127.0.0.1", port), timeout=5) as conn:
        conn.sendall(raw)
        conn.settimeout(2)
        out = b""
        closed = False
        while True:
            try:
                chunk = conn.recv(65536)
            except TimeoutError:
                break
            if not chunk:
                closed = True
                break
            out += chunk
    return out, closed


def _request(
    method: str, target: str, *, body: bytes = b"", extra: str = "", auth: bool = True, version: str = "HTTP/1.1"
) -> bytes:
    head = f"{method} {target} {version}\r\nHost: 127.0.0.1\r\n"
    if auth:
        head += f"Authorization: Bearer {KEY}\r\n"
    if body:
        head += f"Content-Length: {len(body)}\r\nContent-Type: application/json\r\n"
    return (head + extra + "\r\n").encode() + body


def _status(out: bytes) -> int:
    return int(out.split(b" ", 2)[1])


# ── (a) the target is plain origin form, parsed once, before auth ───────────


@pytest.mark.parametrize(
    "target",
    [
        "@other.invalid/v1/models",
        "http://other.invalid/v1/models",
        "*",
        "/v1/./models",
        "/v1/../models",
        "/v1//models",
        "/v1/%63hat/completions",
        "/v1/a%2Fb",
        "/v1/models;x",
        "/v1/models#frag",
        "/v1\\models",
    ],
)
def test_a_target_not_in_plain_origin_form_is_refused_before_any_forward(proxy, target):
    port, upstream = proxy
    out, closed = _send(port, _request("GET", target))
    assert _status(out) == 400
    assert closed
    assert upstream.seen == []


@pytest.mark.parametrize("raw_target", [b"/v1/mod\x01els", b"/v1/mod\xffels", b"/v1/mod\x7fels"])
def test_a_control_or_non_ascii_byte_in_the_target_is_refused(proxy, raw_target):
    port, upstream = proxy
    raw = b"GET " + raw_target + b" HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer " + KEY.encode() + b"\r\n\r\n"
    out, closed = _send(port, raw)
    assert _status(out) == 400
    assert closed
    assert upstream.seen == []


def test_a_malformed_target_is_refused_before_auth(proxy):
    port, upstream = proxy
    out, closed = _send(port, _request("GET", "@other.invalid/v1/models", auth=False))
    assert _status(out) == 400
    assert closed
    assert upstream.seen == []


def test_a_request_line_http_server_rejects_never_reaches_the_checks(proxy):
    port, upstream = proxy
    out, closed = _send(port, _request("GET", "/v1/models", version="HTTP/2.0"))
    # http.server answers 505 before it records the version, so the reply is its bare HTML error page.
    assert b"505" in out
    assert closed
    assert upstream.seen == []


@pytest.mark.parametrize("target", ["/v1/chat/completions/?x=1", "/v1/chat/completions?x", "/v1/completions/"])
def test_admission_matches_every_spelling_of_an_inference_path(proxy, monkeypatch, target):
    port, upstream = proxy
    monkeypatch.setenv("MAXIM_PROXY_CONTEXT_ADMISSION", "1")
    monkeypatch.setattr(lp, "_get_proxy_context_window", lambda: 64)
    body = json.dumps({"messages": [{"role": "user", "content": "word " * 400}], "max_tokens": 32}).encode()
    out, _ = _send(port, _request("POST", target, body=body))
    assert _status(out) == 413
    assert upstream.seen == []


@pytest.mark.parametrize("window", [None, 100_000])
def test_an_inference_prompt_admission_passes_is_forwarded(proxy, monkeypatch, window):
    port, upstream = proxy
    monkeypatch.setenv("MAXIM_PROXY_CONTEXT_ADMISSION", "1")
    monkeypatch.setattr(lp, "_get_proxy_context_window", lambda: window)
    body = json.dumps({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8}).encode()
    out, _ = _send(port, _request("POST", "/v1/chat/completions/", body=body))
    assert _status(out) == 200
    assert upstream.seen == [("POST", "/v1/chat/completions", f"127.0.0.1:{upstream.port}")]


def test_the_raw_path_has_one_reader():
    """``self.path`` is read only inside ``parse_request``; everything else uses the target it stored."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(lp._ProxyHandler)))
    readers = set()
    for fn in ast.walk(tree):
        if isinstance(fn, ast.FunctionDef):
            for node in ast.walk(fn):
                if (
                    isinstance(node, ast.Attribute)
                    and node.attr == "path"
                    and isinstance(node.value, ast.Name)
                    and node.value.id == "self"
                ):
                    readers.add(fn.name)
    assert readers == {"parse_request"}


def test_every_debug_route_dispatches_to_its_own_handler():
    h = object.__new__(lp._ProxyHandler)
    called: list[str] = []
    routes = {
        "/v1/debug/ping": "_handle_debug_ping",
        "/v1/debug/status": "_handle_debug_status",
        "/v1/debug/heartbeat": "_handle_debug_heartbeat",
        "/v1/debug/metrics": "_handle_debug_metrics",
        "/v1/debug/version": "_handle_debug_version",
        "/v1/debug/logs": "_handle_debug_logs",
        "/v1/debug/last-requests": "_handle_debug_last_requests",
        "/v1/debug/vram": "_handle_debug_vram",
        "/v1/debug/deps": "_handle_debug_deps",
    }
    for name in routes.values():
        setattr(h, name, lambda name=name: called.append(name))
    h._send_json = lambda code, body: called.append(f"{code}:{body}")
    for path, name in routes.items():
        assert h._is_debug_path(path)
        called.clear()
        h._route_debug(path)
        assert called == [name]
    assert h._is_debug_path("/v1/debug/install-status")
    h._route_debug("/v1/debug/install-status")
    assert called[-1].startswith("200:")
    assert not h._is_debug_path("/v1/debug/nope")


def test_debug_logs_reads_its_query_from_the_parsed_target(proxy):
    port, upstream = proxy
    out, _ = _send(port, _request("GET", "/v1/debug/logs/?limit=1"))
    assert _status(out) == 200
    assert json.loads(out.split(b"\r\n\r\n", 1)[1])["count"] <= 1
    assert upstream.seen == []


# ── (b) the upstream URL is built from its parts ──────────────────────────────


def test_the_upstream_is_sent_the_parsed_path_on_its_own_host(proxy):
    port, upstream = proxy
    out, _ = _send(port, _request("POST", "/v1/chat/completions/?trace=1", body=b"{}"))
    assert _status(out) == 200
    assert upstream.seen == [("POST", "/v1/chat/completions?trace=1", f"127.0.0.1:{upstream.port}")]


def test_a_double_slash_prefix_never_names_a_host(proxy):
    # Some CPython versions fold a leading "//" to "/" (bpo-43223) before parse_request's checks run, others do
    # not: either the folded path is forwarded on the configured host, or the target is refused.
    port, upstream = proxy
    out, _ = _send(port, _request("GET", "//other.invalid/v1/models"))
    if _status(out) == 400:
        assert upstream.seen == []
    else:
        assert _status(out) == 200
        assert upstream.seen == [("GET", "/other.invalid/v1/models", f"127.0.0.1:{upstream.port}")]


def test_the_url_builder_keeps_the_configured_host():
    target = lp._parse_request_target("/v1/models?x=@other.invalid")
    assert target is not None
    assert lp._upstream_url_for("http://127.0.0.1:8100", target) == "http://127.0.0.1:8100/v1/models?x=@other.invalid"
    assert lp._parse_request_target("@other.invalid/v1/models") is None


def test_the_url_builder_refuses_a_result_on_another_host(monkeypatch):
    monkeypatch.setattr(lp, "urlunsplit", lambda parts: "http://other.invalid/v1/models")
    assert lp._upstream_url_for("http://127.0.0.1:8100", lp._RequestTarget(path="/v1/models", query="")) is None


def test_a_url_left_on_another_host_is_refused_not_raised(proxy, monkeypatch):
    port, upstream = proxy
    monkeypatch.setattr(lp, "_upstream_url_for", lambda base, target: None)
    # Not /v1/models: the proxy answers that one itself and never builds an upstream URL for it (#1609).
    out, closed = _send(port, _request("GET", "/v1/embeddings"))
    assert _status(out) == 400
    assert closed
    assert upstream.seen == []


def test_hop_by_hop_and_connection_named_headers_are_not_forwarded():
    h = object.__new__(lp._ProxyHandler)
    h.headers = {
        "Connection": "keep-alive, X-Secret-Hop",
        "X-Secret-Hop": "1",
        "TE": "trailers",
        "Trailer": "X-T",
        "Upgrade": "h2c",
        "Content-Type": "application/json",
    }
    assert h._forwarded_headers() == {"Content-Type": "application/json"}


# ── (c) headers and body framing: one plain, bounded Content-Length ──────────


def test_transfer_encoding_is_refused_and_its_body_is_never_read_as_a_request(proxy):
    port, upstream = proxy
    smuggled = b"0\r\n\r\nGET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer " + KEY.encode()
    smuggled += b"\r\n\r\n"
    out, closed = _send(port, _request("POST", "/v1/models", extra="Transfer-Encoding: chunked\r\n") + smuggled)
    assert _status(out) == 411
    assert out.count(b"HTTP/1.1 ") == 1
    assert closed
    assert upstream.seen == []


def test_a_header_name_with_whitespace_is_refused(proxy):
    port, upstream = proxy
    smuggled = b"0\r\n\r\nGET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"
    out, closed = _send(port, _request("POST", "/v1/models", extra="Transfer-Encoding : chunked\r\n") + smuggled)
    assert _status(out) == 400
    assert out.count(b"HTTP/1.1 ") == 1
    assert closed
    assert upstream.seen == []


@pytest.mark.parametrize("value", ["-1", "+2", "2, 2", "0x2"])
def test_a_malformed_content_length_is_refused_with_the_connection_closed(proxy, value):
    port, upstream = proxy
    out, closed = _send(port, _request("POST", "/v1/models", extra=f"Content-Length: {value}\r\n") + b"{}")
    assert _status(out) == 400
    assert closed
    assert upstream.seen == []


def test_two_different_content_lengths_are_refused(proxy):
    port, upstream = proxy
    extra = "Content-Length: 2\r\nContent-Length: 3\r\n"
    out, closed = _send(port, _request("POST", "/v1/models", extra=extra) + b"{}x")
    assert _status(out) == 400
    assert closed
    assert upstream.seen == []


def test_an_oversized_body_is_refused_before_any_read(proxy):
    port, upstream = proxy
    huge = lp._MAX_REQUEST_BODY_BYTES + 1
    out, closed = _send(port, _request("POST", "/v1/chat/completions", extra=f"Content-Length: {huge}\r\n") + b"{}")
    assert _status(out) == 413
    assert closed
    assert upstream.seen == []


def test_a_body_at_the_cap_is_not_refused_by_the_gate():
    from email.message import Message

    msg = Message()
    msg["Content-Length"] = str(lp._MAX_REQUEST_BODY_BYTES)
    assert lp._framing_refusal(msg) is None
    msg.replace_header("Content-Length", str(lp._MAX_REQUEST_BODY_BYTES + 1))
    assert lp._framing_refusal(msg)[0] == 413
