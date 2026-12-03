"""#1898: the leader proxy relays a streamed completion as it arrives, not in 16 KB bursts.

A real fake upstream sends one SSE event, then holds the stream open until the test has seen that event through a
real proxy. Before the fix the proxy relayed with ``iter_bytes(chunk_size=16384)``, which holds bytes until 16 KB
have arrived, so the client saw nothing until the upstream finished: the first test failed on that code.

The relayed body is the DECODED one (httpx decodes it), so an upstream ``Content-Encoding`` must not be forwarded
with it: the last test.
"""

from __future__ import annotations

import contextlib
import gzip
import http.client
import socket
import threading
import time
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from maxim.runtime.leader_proxy import ProxyAuth, start_leader_proxy

KEY = "k" * 43
EVENT_1 = b'data: {"choices":[{"delta":{"content":"one"}}]}\n\n'
EVENT_2 = b'data: {"choices":[{"delta":{"content":"two"}}]}\n\n'
DONE = b"data: [DONE]\n\n"
REQUEST = b'{"messages":[{"role":"user","content":"hi"}],"max_tokens":8,"stream":true}'


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wait_listening(port: int) -> None:
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
            return
        except OSError:
            time.sleep(0.02)
    raise AssertionError(f"nothing listening on {port}")


@contextlib.contextmanager
def _proxy_before(respond: Callable[[BaseHTTPRequestHandler], None]) -> Iterator[http.client.HTTPConnection]:
    """A real upstream answering every POST with ``respond``, a real proxy in front of it, and a client connection
    to the proxy. Every socket is closed on exit, on a failure too."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802 (http.server's name)
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            respond(self)
            self.close_connection = True

        def log_message(self, *args: object) -> None:
            pass

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=upstream.serve_forever, daemon=True).start()
    proxy_port = _free_port()
    proxy = start_leader_proxy(
        auth=ProxyAuth.bearer(KEY), bind_host="127.0.0.1", proxy_port=proxy_port, upstream_port=upstream.server_port
    )
    assert proxy is not None
    conn = http.client.HTTPConnection("127.0.0.1", proxy_port, timeout=15)
    try:
        _wait_listening(proxy_port)
        yield conn
    finally:
        conn.close()
        proxy.shutdown()
        proxy.server_close()
        upstream.shutdown()
        upstream.server_close()


def _post(conn: http.client.HTTPConnection) -> http.client.HTTPResponse:
    conn.request(
        "POST",
        "/v1/chat/completions",
        body=REQUEST,
        headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"},
    )
    return conn.getresponse()


def _sse(release: threading.Event) -> Callable[[BaseHTTPRequestHandler], None]:
    """EVENT_1, then wait (up to 10 s) for ``release``, then EVENT_2 and [DONE]."""

    def respond(h: BaseHTTPRequestHandler) -> None:
        h.send_response(200)
        h.send_header("Content-Type", "text/event-stream")
        h.send_header("Connection", "close")
        h.end_headers()
        h.wfile.write(EVENT_1)
        h.wfile.flush()
        release.wait(timeout=10)
        h.wfile.write(EVENT_2 + DONE)
        h.wfile.flush()

    return respond


def _next_data_line(resp: http.client.HTTPResponse) -> bytes:
    while True:
        line = resp.readline()
        if not line or line.startswith(b"data:"):
            return line


def _line(event: bytes) -> bytes:
    return event.strip(b"\n") + b"\n"


def test_the_first_event_reaches_the_client_while_the_upstream_is_still_generating() -> None:
    release = threading.Event()
    try:
        with _proxy_before(_sse(release)) as conn:
            resp = _post(conn)
            assert resp.status == 200

            got: list[bytes] = []
            reader = threading.Thread(target=lambda: got.append(_next_data_line(resp)), daemon=True)
            reader.start()
            reader.join(timeout=3)
            # The upstream is still blocked on ``release``: the first event can only have arrived if it was
            # relayed as it came, not held back for 16 KB or the end of the body.
            assert got and got[0] == _line(EVENT_1), f"first event not relayed while upstream open: {got}"

            release.set()
            assert _next_data_line(resp) == _line(EVENT_2)
            assert _next_data_line(resp) == _line(DONE)
            resp.close()
    finally:
        release.set()


def test_the_whole_body_still_arrives_in_order_when_the_upstream_does_not_pause() -> None:
    release = threading.Event()
    release.set()
    with _proxy_before(_sse(release)) as conn:
        resp = _post(conn)
        assert resp.status == 200
        body = resp.read()
        assert body.count(b"data:") == 3
        assert body.index(EVENT_1) < body.index(EVENT_2) < body.index(DONE)


def test_a_compressed_upstream_body_is_relayed_decoded_without_its_content_encoding() -> None:
    payload = b'{"choices":[{"message":{"content":"hi"}}],"usage":{"prompt_tokens":3,"completion_tokens":1}}'

    def respond(h: BaseHTTPRequestHandler) -> None:
        packed = gzip.compress(payload)
        h.send_response(200)
        h.send_header("Content-Type", "application/json")
        h.send_header("Content-Encoding", "gzip")
        h.send_header("Content-Length", str(len(packed)))
        h.end_headers()
        h.wfile.write(packed)
        h.wfile.flush()

    with _proxy_before(respond) as conn:
        resp = _post(conn)
        assert resp.status == 200
        assert resp.getheader("Content-Encoding") is None
        assert resp.read() == payload
