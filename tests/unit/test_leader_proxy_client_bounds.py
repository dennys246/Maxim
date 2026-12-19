"""The LeaderProxy bounds what a client that has not authenticated can hold: how long it may wait to send a
request, how long its request head may take, whether its connection is kept, and how many connections are open.

Real sockets against a real ``start_leader_proxy`` server on 127.0.0.1, except where a unit is named.
"""

from __future__ import annotations

import http.client
import socket
import socketserver
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from maxim.runtime import leader_proxy as lp
from maxim.runtime.leader_proxy import ProxyAuth, start_leader_proxy

KEY = "k" * 43
AUTH = {"Authorization": f"Bearer {KEY}"}


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def proxy() -> Iterator[tuple[lp._LeaderProxyServer, int]]:
    port = _free_port()
    server = start_leader_proxy(
        auth=ProxyAuth.bearer(KEY), bind_host="127.0.0.1", proxy_port=port, upstream_port=_free_port()
    )
    assert isinstance(server, lp._LeaderProxyServer)
    try:
        yield server, port
    finally:
        server.shutdown()
        server.server_close()


def _closed_by_server(sock: socket.socket, within_s: float) -> float:
    """Seconds until the server closed ``sock`` (EOF or reset); fails if it is still open after ``within_s``."""
    start = time.monotonic()
    sock.settimeout(within_s)
    try:
        while sock.recv(4096):
            pass
    except ConnectionResetError:
        pass
    except TimeoutError:
        pytest.fail(f"the server kept the connection open past {within_s} s")
    return time.monotonic() - start


def _slots_free(server: lp._LeaderProxyServer, expected: int, within_s: float = 3.0) -> None:
    deadline = time.monotonic() + within_s
    while time.monotonic() < deadline:
        if server._connection_slots._value == expected:  # type: ignore[attr-defined]
            return
        time.sleep(0.02)
    assert server._connection_slots._value == expected  # type: ignore[attr-defined]


def test_a_connection_that_never_sends_a_request_is_closed(proxy, monkeypatch) -> None:
    monkeypatch.setattr(lp, "_FIRST_REQUEST_WAIT_S", 0.5)
    server, port = proxy
    with socket.create_connection(("127.0.0.1", port)) as sock:
        assert _closed_by_server(sock, within_s=5.0) < 3.0
    _slots_free(server, server.max_connections)  # its handler thread ended and gave its slot back


def test_a_trickled_request_head_is_cut_at_its_deadline(proxy, monkeypatch) -> None:
    """One byte every 0.2 s: no single recv waits long, so only the head's own deadline ends it."""
    monkeypatch.setattr(lp, "_REQUEST_HEAD_DEADLINE_S", 1.0)
    _, port = proxy
    head = b"GET /v1/debug/ping HTTP/1.1\r\nHost: x\r\nX-Pad: " + b"a" * 200
    with socket.create_connection(("127.0.0.1", port)) as sock:
        start = time.monotonic()
        cut = None
        for byte in head:
            try:
                sock.sendall(bytes([byte]))
            except OSError:
                cut = time.monotonic() - start
                break
            time.sleep(0.2)
            sock.setblocking(False)
            try:
                if sock.recv(4096) == b"":
                    cut = time.monotonic() - start
                    break
            except BlockingIOError:
                pass
            except ConnectionResetError:
                cut = time.monotonic() - start
                break
            finally:
                sock.setblocking(True)
        assert cut is not None, "the whole trickled head was accepted"
        assert cut < 3.0


def test_an_authenticated_client_keeps_its_connection_across_requests(proxy) -> None:
    _, port = proxy
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request("GET", "/v1/debug/ping", headers=AUTH)
        first = conn.getresponse()
        first.read()
        sock = conn.sock
        conn.request("GET", "/v1/debug/ping", headers=AUTH)
        second = conn.getresponse()
        second.read()
        assert (first.status, second.status) == (200, 200)
        assert conn.sock is sock  # the same connection served both
    finally:
        conn.close()


def test_server_close_ends_a_kept_alive_connection_and_its_handler() -> None:
    """A pooled client keeps its authenticated connection open after the response; closing the server must end
    that connection and its handler thread, not leave them waiting out the keep-alive idle."""
    port = _free_port()
    server = start_leader_proxy(
        auth=ProxyAuth.bearer(KEY), bind_host="127.0.0.1", proxy_port=port, upstream_port=_free_port()
    )
    assert isinstance(server, lp._LeaderProxyServer)
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request("GET", "/v1/debug/ping", headers=AUTH)
        resp = conn.getresponse()
        resp.read()
        assert resp.status == 200
        assert len(server._open_requests) == 1  # kept alive, its handler waiting for the next request
        server.shutdown()
        start = time.monotonic()
        server.server_close()
        assert time.monotonic() - start < lp._LeaderProxyServer._CLOSE_WAIT_S
        assert not server._open_requests  # the handler exited before server_close returned
        _slots_free(server, server.max_connections, within_s=0.5)
        assert _closed_by_server(conn.sock, within_s=2.0) < 2.0
    finally:
        conn.close()


def test_server_close_waits_bounded_for_a_handler_waiting_on_the_upstream(monkeypatch, caplog) -> None:
    """A handler waiting on the upstream is not interrupted by closing its client: ``server_close`` waits
    ``_CLOSE_WAIT_S`` for it, warns, and returns; a second call returns at once."""
    monkeypatch.setattr(lp._LeaderProxyServer, "_CLOSE_WAIT_S", 0.5)
    release = threading.Event()

    class Upstream(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802 (http.server's name)
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            release.wait(10.0)
            body = b'{"choices":[]}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: object) -> None:
            pass

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
    upstream_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    upstream_thread.start()
    port = _free_port()
    server = start_leader_proxy(
        auth=ProxyAuth.bearer(KEY), bind_host="127.0.0.1", proxy_port=port, upstream_port=upstream.server_port
    )
    assert isinstance(server, lp._LeaderProxyServer)
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request("POST", "/v1/chat/completions", body=b"{}", headers={**AUTH, "Content-Type": "application/json"})
        deadline = time.monotonic() + 3.0
        while not server._open_requests and time.monotonic() < deadline:
            time.sleep(0.02)
        time.sleep(0.2)  # the handler is now waiting on the upstream
        server.shutdown()
        with caplog.at_level("WARNING", logger=lp.logger.name):
            start = time.monotonic()
            server.server_close()
            took = time.monotonic() - start
        assert 0.4 < took < 1.5
        assert any("still running" in r.getMessage() for r in caplog.records)
        with pytest.raises((http.client.HTTPException, OSError)):
            conn.getresponse().read()  # the client's connection was ended
        start = time.monotonic()
        server.server_close()
        assert time.monotonic() - start < 0.2
    finally:
        conn.close()
        release.set()
        deadline = time.monotonic() + 5.0
        while server._open_requests and time.monotonic() < deadline:
            time.sleep(0.02)
        upstream.shutdown()
        upstream.server_close()
        upstream_thread.join(5.0)


def test_an_unauthenticated_options_does_not_keep_the_connection(proxy) -> None:
    """A CORS preflight needs no key; were its connection kept, one OPTIONS every 29 s would hold a thread."""
    _, port = proxy
    with socket.create_connection(("127.0.0.1", port)) as sock:
        sock.sendall(b"OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: x\r\n\r\n")
        sock.settimeout(5.0)
        reply = b""
        while b"\r\n\r\n" not in reply:
            reply += sock.recv(4096)
        assert reply.startswith(b"HTTP/1.1 204")
        assert b"connection: close" in reply.lower()
        assert _closed_by_server(sock, within_s=5.0) < 3.0


def test_connections_over_the_cap_are_closed_unserved_and_the_cap_frees(monkeypatch) -> None:
    monkeypatch.setattr(lp, "_CONNECTION_HEADROOM", 2)
    monkeypatch.setenv("MAXIM_PROXY_MAX_CONCURRENT", "0")  # cap = headroom + admission cap = 2
    monkeypatch.setattr(lp, "_FIRST_REQUEST_WAIT_S", 10.0)
    port = _free_port()
    server = start_leader_proxy(
        auth=ProxyAuth.bearer(KEY), bind_host="127.0.0.1", proxy_port=port, upstream_port=_free_port()
    )
    assert isinstance(server, lp._LeaderProxyServer)
    held = [socket.create_connection(("127.0.0.1", port)) for _ in range(2)]
    try:
        _slots_free(server, 0)
        with socket.create_connection(("127.0.0.1", port)) as extra:
            assert _closed_by_server(extra, within_s=5.0) < 3.0
        for sock in held:
            sock.close()
        held = []
        _slots_free(server, 2)
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            conn.request("GET", "/v1/debug/ping", headers=AUTH)
            assert conn.getresponse().status == 200
        finally:
            conn.close()
    finally:
        for sock in held:
            sock.close()
        server.shutdown()
        server.server_close()


def test_the_connection_cap_grows_with_the_admission_cap(monkeypatch) -> None:
    """An operator who raises MAXIM_PROXY_MAX_CONCURRENT raises the connection cap with it (128 by default)."""
    for admitted, cap in (("4", 128), ("40", 164)):
        monkeypatch.setenv("MAXIM_PROXY_MAX_CONCURRENT", admitted)
        port = _free_port()
        server = start_leader_proxy(
            auth=ProxyAuth.bearer(KEY), bind_host="127.0.0.1", proxy_port=port, upstream_port=_free_port()
        )
        assert isinstance(server, lp._LeaderProxyServer)
        try:
            assert server.max_connections == cap
        finally:
            server.shutdown()
            server.server_close()


def test_a_thread_that_cannot_start_gives_its_slot_back(monkeypatch) -> None:
    """Unit: the exhaustion case itself (``can't start new thread``) must not leak a slot of the cap."""

    def _no_thread(self, request, client_address):
        raise RuntimeError("can't start new thread")

    server = lp._LeaderProxyServer(("127.0.0.1", 0), lp._ProxyHandler, max_connections=8)
    monkeypatch.setattr(socketserver.ThreadingMixIn, "process_request", _no_thread)
    a, b = socket.socketpair()
    try:
        with pytest.raises(RuntimeError):
            server.process_request(a, ("127.0.0.1", 0))
        assert server._connection_slots._value == 8  # type: ignore[attr-defined]
    finally:
        a.close()
        b.close()
        server.server_close()


def test_disarming_the_head_restores_the_per_operation_timeout() -> None:
    """Unit: the head's shrinking timeout must not carry into the body reads and the response writes."""
    a, b = socket.socketpair()
    try:
        raw = lp._ClientSocketIO(a)
        raw.arm(5.0)
        b.sendall(b"x")
        assert raw.readinto(bytearray(1)) == 1
        assert a.gettimeout() is not None and a.gettimeout() <= lp._REQUEST_HEAD_DEADLINE_S
        raw.disarm()
        assert a.gettimeout() == lp._CLIENT_IO_TIMEOUT_S
        raw.close()
    finally:
        a.close()
        b.close()


def test_a_large_body_to_a_slow_live_reader_is_not_cut(monkeypatch) -> None:
    """Unit: ``sendall``'s timeout bounds a whole call; the writer slices, so the bound is per slice."""
    monkeypatch.setattr(lp, "_WRITE_SLICE_BYTES", 16 * 1024)
    a, b = socket.socketpair()
    a.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 16 * 1024)
    b.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 16 * 1024)
    a.settimeout(0.5)
    body = b"z" * (1024 * 1024)
    received = bytearray()

    def _slow_reader() -> None:
        while len(received) < len(body):
            chunk = b.recv(16 * 1024)  # 64 reads x 10 ms: longer than the timeout on any OS
            if not chunk:
                return
            received.extend(chunk)
            time.sleep(0.01)

    reader = threading.Thread(target=_slow_reader, daemon=True)
    reader.start()
    try:
        start = time.monotonic()
        assert lp._SlicedSocketWriter(a).write(body) == len(body)
        reader.join(10)
        assert bytes(received) == body
        assert time.monotonic() - start > 0.5  # longer than the timeout: a single sendall would have been cut
    finally:
        a.close()
        b.close()


def test_a_head_that_stalls_part_way_is_cut_at_its_deadline_not_the_io_timeout(proxy, monkeypatch) -> None:
    """A partial head, then silence: the one recv waiting for the rest must end at the head's deadline (1 s
    here), not wait the per-operation timeout (30 s)."""
    monkeypatch.setattr(lp, "_REQUEST_HEAD_DEADLINE_S", 1.0)
    _, port = proxy
    with socket.create_connection(("127.0.0.1", port)) as sock:
        sock.sendall(b"GET /v1/debug/ping HTTP/1.1\r\nHost: x\r\n")
        assert _closed_by_server(sock, within_s=10.0) < 3.0


def test_an_authenticated_connection_waits_the_keepalive_idle_not_the_first_request_wait(proxy, monkeypatch) -> None:
    """After an authenticated request the connection outlasts a new connection's first-byte wait, so cloudflared can
    reuse a pooled connection it still believes is live (its pool keeps them 90 s; the proxy 100 s)."""
    monkeypatch.setattr(lp, "_FIRST_REQUEST_WAIT_S", 0.5)
    monkeypatch.setattr(lp, "_KEEPALIVE_IDLE_S", 5.0)
    _, port = proxy
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request("GET", "/v1/debug/ping", headers=AUTH)
        conn.getresponse().read()
        sock = conn.sock
        time.sleep(1.5)  # three times the first-request wait
        conn.request("GET", "/v1/debug/ping", headers=AUTH)
        assert conn.getresponse().status == 200
        assert conn.sock is sock
    finally:
        conn.close()


def test_a_streamed_completion_slower_than_the_io_timeout_is_not_cut(monkeypatch) -> None:
    """Upstream silence between events is not client I/O: with the client timeout at 0.5 s and 1 s between events,
    every event arrives and the stream ends normally."""
    monkeypatch.setattr(lp, "_CLIENT_IO_TIMEOUT_S", 0.5)
    events = [b'data: {"choices":[{"delta":{"content":"%d"}}]}\n\n' % i for i in range(3)]

    class Upstream(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802 (http.server's name)
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            for event in [*events, b"data: [DONE]\n\n"]:
                time.sleep(1.0)
                self.wfile.write(event)
                self.wfile.flush()
            self.close_connection = True

        def log_message(self, *args: object) -> None:
            pass

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
    threading.Thread(target=upstream.serve_forever, daemon=True).start()
    port = _free_port()
    server = start_leader_proxy(
        auth=ProxyAuth.bearer(KEY), bind_host="127.0.0.1", proxy_port=port, upstream_port=upstream.server_port
    )
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
    try:
        assert server is not None
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=b'{"messages":[{"role":"user","content":"hi"}],"max_tokens":8,"stream":true}',
            headers={**AUTH, "Content-Type": "application/json"},
        )
        resp = conn.getresponse()
        body = resp.read()  # raises IncompleteRead if the proxy cut the chunked stream
        assert resp.status == 200
        for event in events:
            assert event.strip() in body
        assert b"[DONE]" in body
    finally:
        conn.close()
        if server is not None:
            server.shutdown()
            server.server_close()
        upstream.shutdown()
        upstream.server_close()
