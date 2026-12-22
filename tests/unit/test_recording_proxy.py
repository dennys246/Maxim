"""scripts/recording_proxy.py: the coding-agent line's OpenAI-compatible recording pass-through (P0).

Each "how could this input lie" line in the module docstring, and each store-contract bullet, has a test here: the
client gets the upstream's bytes unchanged (plain, streamed, error), every POST leaves one versioned record, auth
is forwarded but never kept, URLs are reduced in what is kept, a failed write or a proxy crash is counted (never
hidden), a stream cut short upstream reaches the client as an error (never a short answer), the store is private and
continues its sequence, and the upstream endpoint dials private addresses only.
"""

from __future__ import annotations

import http.client
import json
import os
import socket
import stat
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from maxim.utils import http as mhttp
from scripts import recording_proxy as RP

pytestmark = pytest.mark.timeout(60)

SSE_EVENTS = [
    {"model": "m", "choices": [{"index": 0, "delta": {"content": "Hel"}}]},
    {"model": "m", "choices": [{"index": 0, "delta": {"content": "lo"}}]},
    {
        "model": "m",
        "choices": [
            {
                "index": 0,
                "delta": {"tool_calls": [{"index": 0, "id": "c1", "function": {"name": "run_", "arguments": '{"a"'}}]},
            }
        ],
    },
    {
        "model": "m",
        "choices": [
            {"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"name": "tests", "arguments": ":1}"}}]}}
        ],
    },
    {"model": "m", "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
]
SSE_BODY = "".join(f"data: {json.dumps(e)}\n\n" for e in SSE_EVENTS) + "data: [DONE]\n\n"


class _Upstream(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    seen: list[dict[str, Any]] = []

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        pass

    def _send(self, status: int, body: bytes, ctype: str = "application/json") -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/v1/missing":
            self._send(404, json.dumps({"error": {"message": "no such route"}}).encode())
            return
        self._send(200, json.dumps({"data": [{"id": "m"}]}).encode())

    def do_POST(self) -> None:  # noqa: N802
        raw = self.rfile.read(int(self.headers["Content-Length"]))
        try:
            body = json.loads(raw)
        except ValueError:
            body = {"_raw": raw.decode()}
        type(self).seen.append({"path": self.path, "headers": dict(self.headers), "body": body, "raw": raw})
        if self.path == "/v1/bad":
            self._send(400, json.dumps({"error": {"message": "bad request"}}).encode())
        elif self.path == "/v1/busy":
            self.send_response(429)
            self.send_header("Content-Type", "application/json")
            self.send_header("Retry-After", "7")
            payload = b'{"error":{"message":"busy"}}'
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        elif self.path == "/v1/cut":  # promises more than it sends, then hangs up mid-stream
            half = SSE_BODY.encode()[:60]
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(SSE_BODY)))
            self.end_headers()
            self.wfile.write(half)
            self.wfile.flush()
            self.close_connection = True
            self.connection.shutdown(socket.SHUT_RDWR)
        elif self.path == "/v1/nodone":  # ends cleanly but never sends [DONE]
            self._send(200, SSE_BODY.replace("data: [DONE]\n\n", "").encode(), "text/event-stream")
        elif self.path == "/v1/slow":  # a slow chunked stream, for a client that hangs up mid-way
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            try:
                for _ in range(50):
                    chunk = b'data: {"choices":[{"index":0,"delta":{"content":"x"}}]}\n\n'
                    self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
                    self.wfile.flush()
                    time.sleep(0.05)
                self.wfile.write(b"0\r\n\r\n")
            except OSError:
                pass
        elif body.get("stream"):
            self._send(200, SSE_BODY.encode(), "text/event-stream")
        else:
            reply = {"model": "m", "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}}]}
            payload = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("X-Maxim-Queue-Depth", "3")
            self.send_header("X-Upstream-Private", "no")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)


@pytest.fixture
def upstream() -> Iterator[str]:
    _Upstream.seen = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Upstream)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


@pytest.fixture
def proxy(upstream: str, tmp_path: Path) -> Iterator[RP.RecordingProxy]:
    p = RP.RecordingProxy(upstream, tmp_path / "store", role="aut")
    t = threading.Thread(target=p.serve_forever, daemon=True)
    t.start()
    yield p
    p.shutdown()


def _call(
    p: RP.RecordingProxy,
    method: str,
    path: str,
    body: Any = None,
    headers: dict[str, str] | None = None,
    *,
    raw: bytes | None = None,
) -> tuple[int, bytes]:
    status, data, _ = _call_full(p, method, path, body, headers, raw=raw)
    return status, data


def _call_full(
    p: RP.RecordingProxy,
    method: str,
    path: str,
    body: Any = None,
    headers: dict[str, str] | None = None,
    *,
    raw: bytes | None = None,
) -> tuple[int, bytes, dict[str, str]]:
    host, port = p.address
    conn = http.client.HTTPConnection(host, port, timeout=10)
    payload = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    conn.request(method, path, body=payload, headers={"Content-Type": "application/json", **(headers or {})})
    resp = conn.getresponse()
    try:
        data = resp.read()
    finally:
        conn.close()
    return resp.status, data, {k.lower(): v for k, v in resp.getheaders()}


def _counts(stats: dict[str, Any]) -> dict[str, Any]:
    """The counters of a stats reply, without the run identity (tested on its own)."""
    return {k: v for k, v in stats.items() if k not in ("proxy_run_id", "role")}


def _stats(**over: int) -> dict[str, int]:
    base = {
        "received": 1,
        "in_flight": 0,
        "recorded": 1,
        "record_failures": 0,
        "incomplete_streams": 0,
        "proxy_errors": 0,
    }
    return {**base, **over}


def _records(p: RP.RecordingProxy) -> list[dict[str, Any]]:
    """The store's records once every exchange has closed: the harness contract (wait for ``in_flight == 0``), since
    a stream's client can finish before its record is written."""
    deadline = time.monotonic() + 10
    while p.store.stats()["in_flight"] and time.monotonic() < deadline:
        time.sleep(0.01)
    assert p.store.stats()["in_flight"] == 0
    out = []
    for f in sorted(p.store.root.glob("*.json")):
        out.append(RP.load_exchange(f))
    return out


def test_plain_exchange_passes_through_and_is_recorded(proxy: RP.RecordingProxy) -> None:
    body = {"model": "m", "messages": [{"role": "user", "content": "fix the bug"}]}
    status, data = _call(
        proxy,
        "POST",
        "/v1/chat/completions",
        body,
        {"Authorization": "Bearer sk-secret", "X-Maxim-Request-Id": "req-1"},
    )
    assert status == 200
    assert json.loads(data)["choices"][0]["message"]["content"] == "ok"
    # auth reaches the upstream ...
    assert _Upstream.seen[0]["headers"].get("Authorization") == "Bearer sk-secret"
    (rec,) = _records(proxy)
    assert rec["_format_version"] == "1.0"
    assert rec["request_id"] == "req-1"
    assert rec["request"]["body"] == body
    assert rec["response"]["status"] == 200
    assert rec["response"]["body"]["choices"][0]["message"]["content"] == "ok"
    assert rec["stream"] is False and rec["error"] is None
    assert rec["url_scrubbed"] is True and rec["proxy_run_id"] == proxy.store.run_id
    assert rec["role"] == "aut"
    assert rec["maxim_headers"] == {"x-maxim-request-id": "req-1"}
    # ... and is never kept
    assert "sk-secret" not in json.dumps(rec)
    assert _counts(proxy.store.stats()) == _stats()


def test_stream_is_forwarded_byte_for_byte_and_assembled(proxy: RP.RecordingProxy) -> None:
    status, data = _call(proxy, "POST", "/v1/chat/completions", {"model": "m", "stream": True, "messages": []})
    assert status == 200
    assert data.decode() == SSE_BODY
    (rec,) = _records(proxy)
    a = rec["response"]["assembled"]
    assert a["content"] == "Hello"
    assert a["tool_calls"] == [{"id": "c1", "name": "run_tests", "arguments": '{"a":1}'}]
    assert a["finish_reason"] == "tool_calls"
    assert a["events"] == len(SSE_EVENTS) and a["saw_done"] is True
    assert rec["stream_complete"] is True


def test_upstream_error_status_and_body_reach_the_client(proxy: RP.RecordingProxy) -> None:
    status, data = _call(proxy, "POST", "/v1/bad", {"model": "m"})
    assert status == 400
    assert json.loads(data) == {"error": {"message": "bad request"}}
    (rec,) = _records(proxy)
    assert rec["response"]["status"] == 400
    assert rec["error"] is not None


def test_unreachable_upstream_is_a_recorded_502(tmp_path: Path) -> None:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    dead_port = s.getsockname()[1]
    s.close()
    p = RP.RecordingProxy(f"http://127.0.0.1:{dead_port}", tmp_path / "store", role="aut")
    threading.Thread(target=p.serve_forever, daemon=True).start()
    try:
        status, data = _call(p, "POST", "/v1/chat/completions", {"model": "m"})
        assert status == 502
        assert json.loads(data)["error"]["message"] == "recording_proxy: upstream unreachable"
        (rec,) = _records(p)
        assert rec["response"]["status"] == 502 and rec["error"]
    finally:
        p.shutdown()


def test_urls_are_reduced_in_what_is_kept_but_not_in_what_is_forwarded(proxy: RP.RecordingProxy) -> None:
    url = "https://user:pw@example.com/private/path?token=abc"
    _call(proxy, "POST", "/v1/chat/completions", {"model": "m", "messages": [{"role": "user", "content": url}]})
    assert _Upstream.seen[0]["body"]["messages"][0]["content"] == url
    kept = json.dumps(_records(proxy)[0])
    assert "pw@" not in kept and "token=abc" not in kept and "/private/path" not in kept


def test_a_failed_write_is_counted_and_the_client_still_answered(
    proxy: RP.RecordingProxy, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def boom(*_a: Any, **_k: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(RP, "atomic_write_json_at", boom)
    status, _ = _call(proxy, "POST", "/v1/chat/completions", {"model": "m"})
    assert status == 200
    assert _counts(proxy.store.stats()) == _stats(recorded=0, record_failures=1)
    assert any("NOT recorded" in r.getMessage() for r in caplog.records)
    status, data = _call(proxy, "GET", RP.STATS_PATH)
    assert status == 200 and json.loads(data)["record_failures"] == 1


def test_get_passes_through_unrecorded(proxy: RP.RecordingProxy) -> None:
    status, data = _call(proxy, "GET", "/v1/models")
    assert status == 200 and json.loads(data)["data"][0]["id"] == "m"
    assert _records(proxy) == []


def test_upstream_endpoint_dials_private_addresses_only(proxy: RP.RecordingProxy) -> None:
    ep = mhttp.get_endpoint(proxy.endpoint_name)
    assert ep.address_policy == "private"
    assert ep.strict_address_check is True


def test_assemble_stream_counts_malformed_events_and_a_missing_done() -> None:
    raw = b'data: {"choices":[{"index":0,"delta":{"content":"a"}}]}\n\ndata: {not json\n\n: comment\n\n'
    a = RP.assemble_stream(raw)
    assert a["content"] == "a"
    assert a["events"] == 2 and a["malformed_events"] == 1
    assert a["saw_done"] is False


def test_assemble_stream_ignores_other_choices_and_counts_odd_shapes() -> None:
    events = [
        {"choices": [{"index": 1, "delta": {"content": "other"}}]},
        {"choices": [{"index": 0, "text": "legacy"}]},
        [1, 2],
        {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": "x"}]}}]},
        {"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 1}},
    ]
    raw = "".join(f"data: {json.dumps(e)}\n\n" for e in events).encode() + b"data: [DONE]\n\n"
    a = RP.assemble_stream(raw)
    assert a["content"] == "legacy"
    assert a["malformed_events"] == 2
    assert a["usage"] == {"prompt_tokens": 3, "completion_tokens": 1}
    assert a["saw_done"] is True


def test_a_non_json_body_is_forwarded_raw_and_kept_flagged(proxy: RP.RecordingProxy) -> None:
    raw = b'{"model": "m", "temperature": NaN, "stream": true}'
    status, _ = _call(proxy, "POST", "/v1/chat/completions", raw=raw)
    assert status == 200
    assert _Upstream.seen[0]["raw"] == raw  # byte for byte, never re-serialized
    (rec,) = _records(proxy)
    assert rec["request"]["body_is_json"] is False and rec["stream"] is False


def test_stream_request_bytes_are_forwarded_unchanged(proxy: RP.RecordingProxy) -> None:
    raw = b'{"stream":true,  "model":"m","messages":[]}'
    _call(proxy, "POST", "/v1/chat/completions", raw=raw)
    assert _Upstream.seen[0]["raw"] == raw


def test_a_stream_refused_at_open_is_the_upstreams_reply(proxy: RP.RecordingProxy) -> None:
    status, data = _call(proxy, "POST", "/v1/bad", {"model": "m", "stream": True})
    assert status == 400 and json.loads(data)["error"]["message"] == "bad request"
    (rec,) = _records(proxy)
    assert rec["stream"] is True and rec["stream_complete"] is False and rec["error"]


def test_a_stream_cut_upstream_is_an_error_for_the_client_never_a_short_answer(
    proxy: RP.RecordingProxy, caplog: pytest.LogCaptureFixture
) -> None:
    with pytest.raises(http.client.IncompleteRead):
        _call(proxy, "POST", "/v1/cut", {"model": "m", "stream": True})
    (rec,) = _records(proxy)
    assert rec["stream_complete"] is False and rec["error"]
    assert _counts(proxy.store.stats()) == _stats(incomplete_streams=1)
    assert any("incomplete" in r.getMessage() for r in caplog.records)


def test_retry_after_reaches_the_client(proxy: RP.RecordingProxy) -> None:
    status, _, headers = _call_full(proxy, "POST", "/v1/busy", {"model": "m"})
    assert status == 429 and headers.get("retry-after") == "7"


def test_maxim_headers_are_forwarded_and_others_are_not(proxy: RP.RecordingProxy) -> None:
    _call(proxy, "POST", "/v1/chat/completions", {"model": "m"}, {"X-Maxim-Agent-Id": "a1", "X-Other": "no"})
    seen = {k.lower(): v for k, v in _Upstream.seen[0]["headers"].items()}
    assert seen.get("x-maxim-agent-id") == "a1" and "x-other" not in seen
    assert _records(proxy)[0]["maxim_headers"] == {"x-maxim-agent-id": "a1"}


def test_stats_name_the_run_its_records_carry(proxy: RP.RecordingProxy) -> None:
    """A harness fills its run sidecar (M112(f)) from the stats endpoint: run id and role match every record."""
    _call(proxy, "POST", "/v1/chat/completions", {"model": "m"})
    (rec,) = _records(proxy)
    status, data = _call(proxy, "GET", RP.STATS_PATH)
    got = json.loads(data)
    assert status == 200
    assert got["proxy_run_id"] == rec["proxy_run_id"] == proxy.store.run_id
    assert got["role"] == rec["role"] == proxy.store.recorded_role


def test_get_error_passes_through(proxy: RP.RecordingProxy) -> None:
    status, data = _call(proxy, "GET", "/v1/missing")
    assert status == 404 and json.loads(data)["error"]["message"] == "no such route"


def test_stats_path_ignores_a_query(proxy: RP.RecordingProxy) -> None:
    status, data = _call(proxy, "GET", RP.STATS_PATH + "?x=1")
    assert status == 200 and json.loads(data)["received"] == 0


def test_a_post_without_length_is_refused_and_recorded(proxy: RP.RecordingProxy) -> None:
    host, port = proxy.address
    with socket.create_connection((host, port), timeout=10) as s:
        s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n\r\n")
        reply = s.recv(4096)
    assert reply.startswith(b"HTTP/1.1 411")
    (rec,) = _records(proxy)
    assert rec["error"] == "length_required"
    assert _Upstream.seen == []


def test_a_proxy_crash_is_a_recorded_502(proxy: RP.RecordingProxy, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(_body: bytes) -> Any:
        raise RuntimeError("bug")

    monkeypatch.setattr(RP, "_parse_body", boom)
    status, data = _call(proxy, "POST", "/v1/chat/completions", {"model": "m"})
    assert status == 502 and json.loads(data)["error"]["type"] == "proxy_RuntimeError"
    (rec,) = _records(proxy)
    assert rec["error"] == "proxy_RuntimeError"
    assert _counts(proxy.store.stats()) == _stats(proxy_errors=1)


def test_in_flight_counts_an_exchange_until_it_is_recorded(
    proxy: RP.RecordingProxy, monkeypatch: pytest.MonkeyPatch
) -> None:
    gate, entered = threading.Event(), threading.Event()
    real = RP.RecordingStore._write

    def slow(self: RP.RecordingStore, record: dict[str, Any]) -> None:
        entered.set()
        gate.wait(10)
        real(self, record)

    monkeypatch.setattr(RP.RecordingStore, "_write", slow)
    t = threading.Thread(target=_call, args=(proxy, "POST", "/v1/chat/completions", {"model": "m"}))
    t.start()
    assert entered.wait(10)
    assert proxy.store.stats()["in_flight"] == 1 and proxy.store.stats()["recorded"] == 0
    gate.set()
    t.join(10)
    assert _counts(proxy.store.stats()) == _stats()


def test_the_store_is_private_and_a_new_run_continues_its_sequence(tmp_path: Path) -> None:
    root = tmp_path / "store"
    first = RP.RecordingStore(root, role="world")
    first.begin()
    first.finish({"proxy_id": "a" * 32})
    first.close()
    second = RP.RecordingStore(root, role="world")
    second.begin()
    second.finish({"proxy_id": "b" * 32})
    second.close()
    names = sorted(os.listdir(root))
    assert names == [f"00000001-{'a' * 32}.json", f"00000002-{'b' * 32}.json"]
    assert stat.S_IMODE(root.stat().st_mode) == 0o700
    assert all(stat.S_IMODE((root / n).stat().st_mode) == 0o600 for n in names)
    runs = {RP.load_exchange(root / n)["proxy_run_id"] for n in names}
    assert runs == {first.run_id, second.run_id} and len(runs) == 2


def test_shutdown_unregisters_the_upstream_endpoint(upstream: str, tmp_path: Path) -> None:
    p = RP.RecordingProxy(upstream, tmp_path / "store", role="aut")
    threading.Thread(target=p.serve_forever, daemon=True).start()
    p.shutdown()
    assert not mhttp.is_registered(p.endpoint_name)


def test_a_proxy_records_for_exactly_one_named_role(tmp_path: Path) -> None:
    """One proxy per role (owner 2026-12-21): aut and agent train, world (narrator + NPC, one shared router) does not;
    the role is required, anything else is refused, and every record carries it."""
    assert RP.TRAINABLE_ROLES == ("aut", "agent")
    assert RP.RECORDABLE_ROLES == ("aut", "agent", "world")
    for bad in ("unattributed", "narrator", "npc", ""):
        with pytest.raises(ValueError, match="--role"):
            RP.RecordingStore(tmp_path / f"x{bad}", role=bad)
    with pytest.raises(SystemExit):
        RP.main(["--upstream", "http://127.0.0.1:1", "--store", str(tmp_path / "c")])  # --role missing
    store = RP.RecordingStore(tmp_path / "d", role="world")
    store.begin()
    store.finish({"proxy_id": "c" * 32})
    store.close()
    (only,) = (tmp_path / "d").glob("*.json")
    assert RP.load_exchange(only)["role"] == "world"


def test_shutdown_before_serving_neither_hangs_nor_serves(
    upstream: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raised: list[BaseException | None] = []
    monkeypatch.setattr(threading, "excepthook", lambda args: raised.append(args.exc_value))
    p = RP.RecordingProxy(upstream, tmp_path / "store", role="aut")
    p.shutdown()
    t = threading.Thread(target=p.serve_forever, daemon=True)
    t.start()
    t.join(5)
    assert not t.is_alive()
    assert raised == []  # it returned at once, never polled the closed socket


def test_an_absolute_request_target_is_refused_never_dialled(proxy: RP.RecordingProxy) -> None:
    """An absolute-form target would replace the base URL and reach any LAN host: it is refused with 400. (The stdlib
    already rewrites a leading ``//`` to ``/``, so that form only ever reaches the pinned upstream as a path.)"""
    host, port = proxy.address
    for method in (b"GET", b"POST"):
        with socket.create_connection((host, port), timeout=10) as s:
            s.sendall(method + b" http://127.0.0.1:1/x HTTP/1.1\r\nHost: x\r\nContent-Length: 2\r\n\r\n{}")
            assert s.recv(4096).startswith(b"HTTP/1.1 400")
    assert _Upstream.seen == []
    (rec,) = _records(proxy)
    assert rec["error"] == "bad_request_target"
    status, _ = _call(proxy, "POST", "//127.0.0.1:1/x", {"model": "m"})
    assert status == 200 and _Upstream.seen[0]["path"] == "/127.0.0.1:1/x"  # a path on the pinned upstream


def test_a_bad_content_length_is_refused_and_recorded(proxy: RP.RecordingProxy) -> None:
    host, port = proxy.address
    with socket.create_connection((host, port), timeout=10) as s:
        s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: -1\r\n\r\n")
        assert s.recv(4096).startswith(b"HTTP/1.1 400")
    (rec,) = _records(proxy)
    assert rec["error"] == "bad_content_length"
    assert _counts(proxy.store.stats()) == _stats()


def test_a_crash_on_a_kept_alive_connection_still_answers_502(
    proxy: RP.RecordingProxy, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One handler serves every request on a connection: a crash on the second request still gets its 502."""
    host, port = proxy.address
    conn = http.client.HTTPConnection(host, port, timeout=10)
    try:
        conn.request(
            "POST", "/v1/chat/completions", body=b'{"model":"m"}', headers={"Content-Type": "application/json"}
        )
        first = conn.getresponse()
        first.read()
        assert first.status == 200

        def boom(_body: bytes) -> Any:
            raise RuntimeError("bug")

        monkeypatch.setattr(RP, "_parse_body", boom)
        conn.request(
            "POST", "/v1/chat/completions", body=b'{"model":"m"}', headers={"Content-Type": "application/json"}
        )
        second = conn.getresponse()
        second.read()
        assert second.status == 502
    finally:
        conn.close()


def test_maxim_response_headers_come_back_and_others_do_not(proxy: RP.RecordingProxy) -> None:
    _, _, headers = _call_full(proxy, "POST", "/v1/chat/completions", {"model": "m"})
    assert headers.get("x-maxim-queue-depth") == "3"
    assert "x-upstream-private" not in headers


def test_a_stream_that_ends_without_done_is_incomplete(proxy: RP.RecordingProxy) -> None:
    status, data = _call(proxy, "POST", "/v1/nodone", {"model": "m", "stream": True})
    assert status == 200 and b"[DONE]" not in data
    (rec,) = _records(proxy)
    assert rec["error"] is None and rec["stream_complete"] is False
    assert _counts(proxy.store.stats()) == _stats(incomplete_streams=1)


def test_a_client_that_hangs_up_mid_stream_is_recorded_incomplete(proxy: RP.RecordingProxy) -> None:
    host, port = proxy.address
    s = socket.create_connection((host, port), timeout=10)
    body = b'{"model":"m","stream":true}'
    s.sendall(b"POST /v1/slow HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n%s" % (len(body), body))
    assert s.recv(4096).startswith(b"HTTP/1.1 200")
    s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, b"\x01\x00\x00\x00\x00\x00\x00\x00")
    s.close()  # a reset, mid-stream
    (rec,) = _records(proxy)
    assert rec["stream_complete"] is False and rec["error"].startswith("client_")
    assert proxy.store.stats()["incomplete_streams"] == 1


def test_shutdown_waits_for_an_exchange_in_flight(
    upstream: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The store is released only after in-flight exchanges are recorded, so a late write never lands elsewhere."""
    p = RP.RecordingProxy(upstream, tmp_path / "store", role="aut")
    threading.Thread(target=p.serve_forever, daemon=True).start()
    gate, entered = threading.Event(), threading.Event()
    real = RP.RecordingStore._write

    def slow(self: RP.RecordingStore, record: dict[str, Any]) -> None:
        entered.set()
        gate.wait(10)
        real(self, record)

    monkeypatch.setattr(RP.RecordingStore, "_write", slow)
    t = threading.Thread(target=_call, args=(p, "POST", "/v1/chat/completions", {"model": "m"}))
    t.start()
    assert entered.wait(10)
    threading.Timer(1.5, gate.set).start()  # past BaseServer.shutdown's 0.5 s poll: only wait_idle can cover it
    stats = p.shutdown()
    t.join(10)
    assert _counts(stats) == _stats()
    assert len(list((tmp_path / "store").glob("*.json"))) == 1
    p.store.close()  # idempotent: a second close touches nothing


def test_one_store_takes_one_proxy(upstream: str, tmp_path: Path) -> None:
    first = RP.RecordingStore(tmp_path / "s", role="aut")
    try:
        with pytest.raises(RuntimeError, match="in use"):
            RP.RecordingStore(tmp_path / "s", role="world")
    finally:
        first.close()
    RP.RecordingStore(tmp_path / "s", role="world").close()  # free again once the first closed


def test_an_existing_loose_store_is_tightened(tmp_path: Path) -> None:
    root = tmp_path / "loose"
    root.mkdir(mode=0o755)
    os.chmod(root, 0o755)
    RP.RecordingStore(root, role="aut").close()
    assert stat.S_IMODE(root.stat().st_mode) == 0o700


def test_read_timeout_reaches_the_upstream_endpoint(upstream: str, tmp_path: Path) -> None:
    p = RP.RecordingProxy(upstream, tmp_path / "store", role="aut", read_timeout_s=42.0)
    try:
        assert mhttp.get_endpoint(p.endpoint_name).timeouts.read_s == 42.0
    finally:
        p.shutdown()


@pytest.mark.parametrize(
    "payload",
    [
        [1, 2],
        {"_format_version": "9.9", "proxy_run_id": "r", "role": "aut"},
        {"proxy_run_id": "r", "role": "aut"},
        {"_format_version": "1.0", "role": "aut"},
        {"_format_version": "1.0", "proxy_run_id": "r"},
    ],
)
def test_load_exchange_refuses_what_the_exporter_cannot_trust(tmp_path: Path, payload: Any) -> None:
    f = tmp_path / "x.json"
    f.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        RP.load_exchange(f)


def test_the_proxy_log_line_carries_the_callers_request_id(
    proxy: RP.RecordingProxy, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[str | None] = []
    real = mhttp.request

    def spy(*a: Any, **k: Any) -> Any:
        ctx = mhttp.current_context()
        seen.append(ctx.request_id if ctx else None)
        return real(*a, **k)

    monkeypatch.setattr(RP.http, "request", spy)
    _call(proxy, "POST", "/v1/chat/completions", {"model": "m"}, {"X-Maxim-Request-Id": "req-42"})
    _call(proxy, "POST", "/v1/chat/completions", {"model": "m"}, {"X-Maxim-Request-Id": "bad id\twith junk"})
    assert seen[0] == "req-42"
    assert seen[1] and seen[1] != "bad id\twith junk"


def test_get_carries_the_callers_request_id(proxy: RP.RecordingProxy, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str | None] = []
    real = mhttp.request

    def spy(*a: Any, **k: Any) -> Any:
        ctx = mhttp.current_context()
        seen.append(ctx.request_id if ctx else None)
        return real(*a, **k)

    monkeypatch.setattr(RP.http, "request", spy)
    _call(proxy, "GET", "/v1/models", headers={"X-Maxim-Request-Id": "req-get"})
    assert seen == ["req-get"]


def test_a_failed_start_releases_the_store_and_the_endpoint(upstream: str, tmp_path: Path) -> None:
    busy = socket.socket()
    busy.bind(("127.0.0.1", 0))
    busy.listen(1)
    before = set(mhttp._registry.names())
    try:
        with pytest.raises(OSError):
            RP.RecordingProxy(upstream, tmp_path / "store", role="aut", port=busy.getsockname()[1])
    finally:
        busy.close()
    assert set(mhttp._registry.names()) == before
    p = RP.RecordingProxy(upstream, tmp_path / "store", role="aut")  # the store is free again
    p.shutdown()


def test_a_non_ascii_content_length_is_a_400_not_a_crash(proxy: RP.RecordingProxy) -> None:
    host, port = proxy.address
    with socket.create_connection((host, port), timeout=10) as s:
        s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: \xb2\r\n\r\n")
        assert s.recv(4096).startswith(b"HTTP/1.1 400")
    (rec,) = _records(proxy)
    assert rec["error"] == "bad_content_length"
    assert _counts(proxy.store.stats()) == _stats()
