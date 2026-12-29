"""A request to this machine never goes through a proxy, for every client ``maxim.utils.http`` builds.

httpx routes even ``127.0.0.1`` through a configured env or system proxy, so a proxy received each loopback
request, its ``Authorization`` header (a server or mesh key) and its body included. ``utils/http.py::_Client``
sends a loopback destination direct; every other host keeps httpx's proxy rules (#921).

The guard runs in a FRESH interpreter: httpx reads the proxy settings when a client is built, and the endpoint
registry caches its clients for the life of the process. A real capture proxy (a loopback socket server that records
every byte) stands in for the configured proxy, and a loopback upstream records what reaches it.
"""

from __future__ import annotations

import ast
import http.server
import inspect
import json
import socket
import socketserver
import subprocess
import sys
import threading
from pathlib import Path

import httpx
import pytest

from maxim.utils import http as mhttp
from maxim.utils.net import is_loopback_host, is_loopback_url

from tests._child_env import isolation_env, without_maxim_overrides

_REPO_SRC = Path(__file__).resolve().parents[2] / "src"
_KEY = "loopback-guard-secret-key"


class _CaptureProxy(socketserver.ThreadingTCPServer):
    """Records every byte any client sends it. Answers an absolute-form request for ``/redirect-to-loopback`` with
    a 302 to ``redirect_target``; anything else with a 502."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _CaptureHandler)
        self.received: list[bytes] = []
        self.redirect_target = ""
        self.lock = threading.Lock()


class _CaptureHandler(socketserver.BaseRequestHandler):
    def handle(self) -> None:
        self.request.settimeout(2.0)
        data = b""
        try:
            while b"\r\n\r\n" not in data:
                chunk = self.request.recv(65536)
                if not chunk:
                    break
                data += chunk
        except OSError:
            pass
        server = self.server
        assert isinstance(server, _CaptureProxy)
        with server.lock:
            server.received.append(data)
        if b"/redirect-to-loopback" in data.split(b"\r\n", 1)[0]:
            reply = f"HTTP/1.1 302 Found\r\nLocation: {server.redirect_target}\r\nContent-Length: 0\r\n\r\n"
        else:
            reply = "HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
        try:
            self.request.sendall(reply.encode())
        except OSError:
            pass


class _Upstream(http.server.ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, host: str, family: int = socket.AF_INET) -> None:
        self.address_family = family
        super().__init__((host, 0), _UpstreamHandler)
        self.seen: list[tuple[str, str]] = []
        self.redirect_target = ""


class _UpstreamHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args: object) -> None:  # quiet
        pass

    def _answer(self) -> None:
        server = self.server
        assert isinstance(server, _Upstream)
        length = int(self.headers.get("Content-Length") or 0)
        if length:
            self.rfile.read(length)
        server.seen.append((self.path, self.headers.get("Authorization", "")))
        if self.path.startswith("/redirect-out"):
            self.send_response(302)
            self.send_header("Location", server.redirect_target)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        body = b'{"ok": true}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    do_GET = do_POST = _answer  # noqa: N815


def _serve(server: socketserver.BaseServer) -> threading.Thread:
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return thread


def _ipv6_loopback_available() -> bool:
    try:
        with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as s:
            s.bind(("::1", 0))
        return True
    except OSError:
        return False


@pytest.fixture
def servers():
    proxy = _CaptureProxy()
    upstream = _Upstream("127.0.0.1")
    upstream6 = _Upstream("::1", socket.AF_INET6) if _ipv6_loopback_available() else None
    started = [proxy, upstream, *([upstream6] if upstream6 else [])]
    for s in started:
        _serve(s)
    try:
        yield proxy, upstream, upstream6
    finally:
        for s in started:
            s.shutdown()
            s.server_close()


_CHILD = r"""
import json, os, sys, tempfile
from maxim.utils import http

KEY = os.environ["GUARD_KEY"]
results = []

def attempt(kind, target, fn):
    try:
        fn()
        results.append({"kind": kind, "target": target, "outcome": "ok"})
    except Exception as e:  # recorded: the parent decides what each outcome means
        results.append({"kind": kind, "target": target, "outcome": type(e).__name__, "detail": str(e)[:200]})

targets = json.loads(os.environ["GUARD_TARGETS"])
auth = {"Authorization": "Bearer " + KEY}
for target in targets:
    url = target + "/probe"
    attempt("fetch_url:any", target, lambda: http.fetch_url(url, headers=auth, timeout=3))
    attempt("fetch_url:private", target, lambda: http.fetch_url(url, headers=auth, timeout=3, address_policy="private"))
    attempt("fetch_url:public", target, lambda: http.fetch_url(url, headers=auth, timeout=3, address_policy="public"))
    attempt("raw_proxy_forward", target, lambda: http.raw_proxy_forward(url, "GET", headers=auth, body=None, timeout=3))
    def _stream():
        r = http.raw_proxy_forward_streaming(url, "POST", headers=auth, body=b"{}", timeout=3)
        try:
            for _ in r.iter_bytes():
                pass
        finally:
            r.close()
    attempt("raw_proxy_forward_streaming", target, _stream)
    def _download():
        with tempfile.TemporaryDirectory() as d:
            http.download_to_file(url, os.path.join(d, "f"), headers=auth, timeout=3)
    attempt("download_to_file", target, _download)
    name = "guard_" + str(abs(hash(target)))
    http.register_endpoint(http.HTTPEndpoint(name=name, base_url=target, auth_provider=lambda: KEY))
    attempt("registered_get", target, lambda: http.get(name, "/probe"))
    for policy in ("any", "private", "public"):
        def _sdk(policy=policy):
            with http.address_checked_client(policy, timeout=3, base_url=None) as c:
                c.get(url, headers=auth).raise_for_status()
        attempt("address_checked_client:" + policy, target, _sdk)
print(json.dumps(results))
"""


def _run_child(proxy_port: int, targets: list[str], tmp_path: Path, script: str = _CHILD) -> list[dict]:
    env = {k: v for k, v in without_maxim_overrides().items() if not k.lower().endswith("_proxy")}
    proxy_url = f"http://127.0.0.1:{proxy_port}"
    env.update(
        HTTP_PROXY=proxy_url,
        HTTPS_PROXY=proxy_url,
        ALL_PROXY=proxy_url,
        http_proxy=proxy_url,
        https_proxy=proxy_url,
        all_proxy=proxy_url,
        HOME=str(tmp_path),
        PYTHONPATH=str(_REPO_SRC),
        GUARD_KEY=_KEY,
        GUARD_TARGETS=json.dumps(targets),
    )
    env.update(isolation_env())
    env.pop("MAXIM_OFFLINE", None)
    done = subprocess.run(
        [sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=180, check=False
    )
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


def test_no_client_sends_a_loopback_request_through_a_proxy(servers, tmp_path) -> None:
    proxy, upstream, upstream6 = servers
    port = upstream.server_address[1]
    reachable = [f"http://127.0.0.1:{port}", f"http://localhost:{port}"]
    if upstream6 is not None:
        reachable.append(f"http://[::1]:{upstream6.server_address[1]}")
    # Dialled direct, whether or not anything answers there on this platform: what matters is that no byte of them
    # reaches the proxy. (127.0.0.2 is covered by test_loopback_hosts: macOS does not alias it, so a connect there
    # waits out its timeout.)
    unreachable_ok = [
        f"http://foo.localhost:{port}",
        f"http://[::ffff:127.0.0.1]:{port}",
        f"http://0.0.0.0:{port}",
    ]
    results = _run_child(proxy.server_address[1], reachable + unreachable_ok, tmp_path)

    assert proxy.received == [], f"the capture proxy received a loopback request: {proxy.received[:1]!r}"
    leaked = [r for r in results if _KEY in r.get("detail", "")]
    assert not leaked
    for row in results:
        if row["target"] not in reachable:
            continue
        if row["kind"].endswith(":public"):
            # a loopback address is refused by the public policy on the direct dial (it was carried by the proxy)
            assert row["outcome"] != "ok", row
        else:
            assert row["outcome"] == "ok", row
    kinds = {r["kind"] for r in results}
    assert len(kinds) == 10, kinds  # every client kind actually ran
    # the upstream saw the key on the direct path, from each client kind that sends it
    assert any(auth == f"Bearer {_KEY}" for _, auth in upstream.seen)


_CHILD_NON_LOOPBACK = r"""
import json
from maxim.utils import http
out = {}
try:
    http.fetch_url("http://192.0.2.1:9/probe", timeout=http.TimeoutPolicy(connect_s=0.5, read_s=2.0, pool_s=2.0))
    out["fetch"] = "ok"
except Exception as e:
    out["fetch"] = type(e).__name__
print(json.dumps([out]))
"""


def test_a_non_loopback_host_still_goes_through_the_proxy(servers, tmp_path) -> None:
    """#921 is unchanged for every other host: a TEST-NET destination reaches the configured proxy."""
    proxy, _, _ = servers
    _run_child(proxy.server_address[1], [], tmp_path, script=_CHILD_NON_LOOPBACK)
    assert any(b"192.0.2.1" in data for data in proxy.received), proxy.received


_CHILD_REDIRECTS = r"""
import json, os
from maxim.utils import http
out = {}
for policy in ("any", "private"):
    for name, url in (("loopback_to_out", os.environ["GUARD_OUT_URL"]), ("out_to_loopback", os.environ["GUARD_IN_URL"])):
        try:
            with http.address_checked_client(policy, timeout=3, base_url=None) as c:
                out[policy + ":" + name] = c.get(url).status_code
        except Exception as e:
            out[policy + ":" + name] = type(e).__name__
print(json.dumps([out]))
"""


def test_each_redirect_hop_is_routed_on_its_own_host(servers, tmp_path, monkeypatch) -> None:
    """A loopback -> non-loopback hop goes through the proxy; a proxied -> loopback hop goes direct."""
    proxy, upstream, _ = servers
    port = upstream.server_address[1]
    upstream.redirect_target = "http://192.0.2.1:9/after-loopback"
    proxy.redirect_target = f"http://127.0.0.1:{port}/landed"
    monkeypatch.setenv("GUARD_OUT_URL", f"http://127.0.0.1:{port}/redirect-out")
    monkeypatch.setenv("GUARD_IN_URL", "http://192.0.2.1:9/redirect-to-loopback")
    rows = _run_child(proxy.server_address[1], [], tmp_path, script=_CHILD_REDIRECTS)
    out = rows[0]
    first_lines = [data.split(b"\r\n", 1)[0] for data in proxy.received]
    # loopback -> out: the out hop reached the proxy (and its 502 came back) for both policies
    assert sum(b"/after-loopback" in line for line in first_lines) == 2, first_lines
    # out -> loopback: the proxy saw only the first hop; the loopback hop landed on the upstream direct
    assert sum(b"/redirect-to-loopback" in line for line in first_lines) == 2, first_lines
    assert not any(b"/landed" in line for line in first_lines), first_lines
    assert sum(path == "/landed" for path, _ in upstream.seen) == 2, upstream.seen
    assert out["any:out_to_loopback"] == 200 and out["private:out_to_loopback"] == 200, out


def test_the_loopback_route_keeps_the_deadline_and_address_backends(monkeypatch) -> None:
    """Loopback goes to the client's own default transport, so #1902's deadline backend (an abandoned call's read
    ends) and the address check stay on the path it takes."""
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("ALL_PROXY", "http://127.0.0.1:9")
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    for policy, backend in (("any", mhttp._DeadlineBackend), ("private", mhttp._PrivateOnlyBackend)):
        with mhttp.address_checked_client(policy, timeout=3, base_url=None) as client:
            assert client._mounts, "precondition: the proxy is mounted, or this checks nothing"  # noqa: SLF001
            for url in ("http://127.0.0.1:8100/v1/models", "http://localhost:8100/", "http://[::1]:8100/"):
                transport = client._transport_for_url(httpx.URL(url))  # noqa: SLF001
                assert transport is client._transport, (policy, url)  # noqa: SLF001
                assert isinstance(transport._pool._network_backend, backend)  # noqa: SLF001
            other = client._transport_for_url(httpx.URL("http://192.0.2.1/"))  # noqa: SLF001
            assert other is not client._transport, "a non-loopback host must still take the proxy"  # noqa: SLF001


def test_httpx_still_routes_every_send_through_transport_for_url() -> None:
    """``_Client`` works by overriding httpx's private ``_transport_for_url``; fail loudly if httpx stops calling
    it for each request it sends (each redirect hop is a ``_send_single_request``)."""
    source = inspect.getsource(httpx.Client._send_single_request)
    assert "self._transport_for_url(request.url)" in source


def _calls(tree: ast.AST) -> list[tuple[str, ast.Call]]:
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            found.append((ast.unparse(node.func), node))
    return found


def test_every_client_in_http_py_is_the_loopback_direct_client() -> None:
    """A new ``httpx.Client(`` / ``httpx.AsyncClient(`` in ``utils/http.py`` would route loopback through a proxy
    again; every client is built as ``_Client``. A proxy transport is built only in ``_proxy_mounts``."""
    source = Path(mhttp.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    names = [name for name, _ in _calls(tree)]
    assert "httpx.Client" not in names
    assert "httpx.AsyncClient" not in names
    assert names.count("_Client") >= 4
    proxy_owners = []
    for func in ast.walk(tree):
        if isinstance(func, ast.FunctionDef):
            for name, call in _calls(func):
                if name == "httpx.HTTPTransport" and any(k.arg == "proxy" for k in call.keywords):
                    proxy_owners.append(func.name)
    assert proxy_owners == ["_proxy_mounts"], proxy_owners


@pytest.mark.parametrize(
    "host",
    [
        "127.0.0.1",
        "127.0.0.2",
        "127.255.255.254",
        "::1",
        "[::1]",
        "::ffff:127.0.0.1",
        "localhost",
        "LOCALHOST",
        "localhost.",
        "foo.localhost",
        "127.1",
        "0x7f000001",
        "0.0.0.0",
        "0",
        "::",
        "[::]",
    ],
)
def test_loopback_hosts(host: str) -> None:
    assert is_loopback_host(host)


@pytest.mark.parametrize(
    "host",
    [
        "",
        "10.0.0.1",
        "192.168.1.5",
        "100.64.0.1",
        "example.com",
        "localhost.example",
        "128.0.0.1",
        "127.0.0.1.nip.io",
        "127.0.0.999",
        "0x7f.1.2.0x1ff",
    ],
)
def test_non_loopback_hosts(host: str) -> None:
    assert not is_loopback_host(host)


_HERE = ["127.0.0.1", "127.0.0.2", "127.1", "0x7f000001", "0.0.0.0", "0", "[::1]", "[::]", "[::ffff:127.0.0.1]"]
_HERE += ["localhost", "LOCALHOST", "localhost.", "foo.localhost"]
_ELSEWHERE = ["10.0.0.5", "192.168.1.5", "100.64.0.1", "[fd00::5]", "box.local", "8.8.8.8", "example.com"]
_ELSEWHERE += ["localhost.example", "127.0.0.1.nip.io"]


@pytest.mark.parametrize("policy", ["private", "any"])
@pytest.mark.parametrize("scheme", ["http", "https"])
@pytest.mark.parametrize("no_proxy", [None, "listed"])
@pytest.mark.parametrize("host", _HERE + _ELSEWHERE)
def test_the_proxy_verdict_is_the_clients_own_route(host, no_proxy, scheme, policy, monkeypatch) -> None:
    """``env_proxy_carries`` decides whether a server counts as private, so it must say what the client does: here,
    for each host, with the host listed in NO_PROXY and without."""
    proxies = {"http": "http://proxy:3128", "https": "http://proxy:3128"}
    if no_proxy:
        proxies["no"] = host.strip("[]")
    monkeypatch.setattr("httpx._utils.getproxies", lambda: dict(proxies))
    url = f"{scheme}://{host}:8100/v1"
    with mhttp.address_checked_client(policy, timeout=1.0, base_url=url) as client:
        carried = "Proxy" in type(client._transport_for_url(httpx.URL(url))._pool).__name__
    assert mhttp.env_proxy_carries(url) is carried
    if host in _HERE:
        assert not carried
    elif not no_proxy:
        assert carried


def test_the_credential_check_stays_narrow() -> None:
    """``is_loopback_url`` decides whether a local credential may be SENT, so it stays fail-closed: the routing
    check's wider names are not credential-safe."""
    assert not is_loopback_url("http://foo.localhost:8100/")
    assert is_loopback_url("http://127.0.0.1:8100/")
