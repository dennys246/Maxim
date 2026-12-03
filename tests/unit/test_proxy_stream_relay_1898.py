"""#1898: the leader proxy relays a streamed completion as it arrives, not in 16 KB bursts.

A real fake upstream sends one SSE event, then holds the stream open until the test has seen that event through a
real proxy. Before the fix the proxy relayed with ``iter_bytes(chunk_size=16384)``, which holds bytes until 16 KB
have arrived, so the client saw nothing until the upstream finished: the first test failed on that code.
"""

from __future__ import annotations

import http.client
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from maxim.runtime.leader_proxy import ProxyAuth, start_leader_proxy

KEY = "k" * 43
EVENT_1 = b'data: {"choices":[{"delta":{"content":"one"}}]}\n\n'
EVENT_2 = b'data: {"choices":[{"delta":{"content":"two"}}]}\n\n'
DONE = b"data: [DONE]\n\n"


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


def _upstream(release: threading.Event) -> tuple[ThreadingHTTPServer, int]:
    """An SSE upstream: EVENT_1, then wait (up to 10 s) for ``release``, then EVENT_2 and [DONE], then close."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802 (http.server's name)
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(EVENT_1)
            self.wfile.flush()
            release.wait(timeout=10)
            self.wfile.write(EVENT_2 + DONE)
            self.wfile.flush()
            self.close_connection = True

        def log_message(self, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, server.server_address[1]


def _post_stream(port: int) -> http.client.HTTPResponse:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
    conn.request(
        "POST",
        "/v1/chat/completions",
        body=b'{"messages":[{"role":"user","content":"hi"}],"max_tokens":8,"stream":true}',
        headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"},
    )
    return conn.getresponse()


def _next_data_line(resp: http.client.HTTPResponse) -> bytes:
    while True:
        line = resp.readline()
        if not line or line.startswith(b"data:"):
            return line


def test_the_first_event_reaches_the_client_while_the_upstream_is_still_generating() -> None:
    release = threading.Event()
    upstream, upstream_port = _upstream(release)
    proxy_port = _free_port()
    proxy = start_leader_proxy(
        auth=ProxyAuth.bearer(KEY), bind_host="127.0.0.1", proxy_port=proxy_port, upstream_port=upstream_port
    )
    assert proxy is not None
    try:
        _wait_listening(proxy_port)
        resp = _post_stream(proxy_port)
        assert resp.status == 200

        got: list[bytes] = []
        reader = threading.Thread(target=lambda: got.append(_next_data_line(resp)), daemon=True)
        reader.start()
        reader.join(timeout=3)
        # The upstream is still blocked on ``release``: the first event can only have arrived if it was relayed
        # as it came, not held back for 16 KB or the end of the body.
        assert got and got[0] == EVENT_1.strip(b"\n") + b"\n", f"first event not relayed while upstream open: {got}"

        release.set()
        assert _next_data_line(resp) == EVENT_2.strip(b"\n") + b"\n"
        assert _next_data_line(resp) == DONE.strip(b"\n") + b"\n"
        resp.close()
    finally:
        release.set()
        proxy.shutdown()
        upstream.shutdown()


def test_the_whole_body_still_arrives_in_order_when_the_upstream_does_not_pause() -> None:
    release = threading.Event()
    release.set()
    upstream, upstream_port = _upstream(release)
    proxy_port = _free_port()
    proxy = start_leader_proxy(
        auth=ProxyAuth.bearer(KEY), bind_host="127.0.0.1", proxy_port=proxy_port, upstream_port=upstream_port
    )
    assert proxy is not None
    try:
        _wait_listening(proxy_port)
        resp = _post_stream(proxy_port)
        assert resp.status == 200
        body = resp.read()
        assert body.count(b"data:") == 3
        assert body.index(EVENT_1) < body.index(EVENT_2) < body.index(DONE)
        resp.close()
    finally:
        proxy.shutdown()
        upstream.shutdown()
