"""scripts/peer_load_probe.py (release_1_3_5.md line 6 item 1) against an in-process fake OpenAI server.

The fake copies the two behaviours the harness's numbers rest on:
- llama-cpp-python 0.3.36 (``server/app.py``): one generation at a time; with ``interrupt`` on, a newer request
  pre-empts a running STREAM, which then ends with ``data: [DONE]`` and no finish_reason chunk; a BUFFERED request
  is never pre-empted, it queues on the lock.
- LeaderProxy's admission (``_ProxyHandler._check_admission``): past ``cap`` concurrent requests a 429 with
  ``{"error": "Too many concurrent requests"}``; ``/v1/debug/status`` answers with ``maxim_uptime_s`` when
  ``proxy=True``.
No real LLM, no network beyond loopback.
"""

from __future__ import annotations

import importlib.util
import json
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[2]


def _load():
    spec = importlib.util.spec_from_file_location("peer_load_probe_under_test", REPO / "scripts" / "peer_load_probe.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # a private name (dataclasses look the module up); never a scripts/ import name
    spec.loader.exec_module(module)
    return module


plp = _load()


class _Fake:
    def __init__(self, *, cap: int = 4, interrupt: bool = False, tok_s: float = 0.002, proxy: bool = False) -> None:
        self.cap, self.interrupt, self.tok_s, self.proxy = cap, interrupt, tok_s, proxy
        self.admitted = 0
        self.lock = threading.Lock()
        self.outer = threading.Lock()  # llama's generation lock
        self.waiting = 0  # requests waiting for ``outer`` (what pre-empts a running stream)
        self.dropped = threading.Event()
        self.request_ids: list[str] = []


def _handler(fake: _Fake):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a: Any) -> None:
            pass

        def _json(self, code: int, payload: dict) -> None:
            body = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path.endswith("/models"):
                self._json(200, {"data": [{"id": "fake-model"}]})
            elif self.path.endswith("/debug/status") and fake.proxy:
                self._json(200, {"status": "ok", "maxim_uptime_s": 1.0, "llm_model": "fake-model"})
            elif self.path.endswith("/debug/version") and fake.proxy:
                self._json(200, {"version": "9.9.9", "git_hash": None})
            else:
                self._json(404, {"detail": "Not Found"})

        def do_POST(self) -> None:
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            fake.request_ids.append(self.headers.get("X-Maxim-Request-Id", ""))
            with fake.lock:
                if fake.admitted >= fake.cap:
                    self._json(429, {"error": "Too many concurrent requests", "queue_depth": fake.admitted})
                    return
                fake.admitted += 1
            try:
                if req.get("stream"):
                    self._stream(int(req["max_tokens"]))
                else:
                    self._buffered(int(req["max_tokens"]))
            finally:
                with fake.lock:
                    fake.admitted -= 1

        def _acquire(self) -> None:
            with fake.lock:
                fake.waiting += 1
            fake.outer.acquire()
            with fake.lock:
                fake.waiting -= 1

        def _buffered(self, n: int) -> None:
            self._acquire()
            try:
                for _ in range(n):
                    time.sleep(fake.tok_s)
            finally:
                fake.outer.release()
            self._json(
                200,
                {
                    "choices": [{"message": {"content": "one " * n}, "finish_reason": "length"}],
                    "usage": {"completion_tokens": n},
                },
            )

        def _stream(self, n: int) -> None:
            self.send_response(200)  # llama sends stream headers before taking the lock
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()

            def send(text: str) -> None:
                data = text.encode()
                self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
                self.wfile.flush()

            self._acquire()
            try:
                send(f"data: {json.dumps({'choices': [{'delta': {'role': 'assistant'}}]})}\r\n\r\n")
                for i in range(n):
                    if fake.interrupt and fake.waiting:
                        send("data: [DONE]\r\n\r\n")  # app.py: [DONE], no finish_reason chunk
                        break
                    time.sleep(fake.tok_s)
                    last = i == n - 1
                    event = {"choices": [{"delta": {"content": "one "}, "finish_reason": "length" if last else None}]}
                    send(f"data: {json.dumps(event)}\r\n\r\n")
                else:
                    send("data: [DONE]\r\n\r\n")
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            except OSError:
                fake.dropped.set()
                self.close_connection = True
            finally:
                fake.outer.release()

    return H


@pytest.fixture
def server():
    started = []

    def make(**kw: Any):
        fake = _Fake(**kw)
        srv = ThreadingHTTPServer(("127.0.0.1", 0), _handler(fake))
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        started.append(srv)
        return fake, plp.Target(base=f"http://127.0.0.1:{srv.server_address[1]}/v1", key=None, timeout_s=20)

    yield make
    for srv in started:
        srv.shutdown()
        srv.server_close()


@pytest.fixture
def no_config(monkeypatch):
    monkeypatch.setattr(plp, "target_from_config", lambda: ("", None, None))


# ── pure helpers ──────────────────────────────────────────────────────────────────────────────────────────────────


def test_percentile_is_nearest_rank() -> None:
    assert plp.percentile([], 50) is None
    assert plp.percentile([3.0, 1.0, 2.0], 50) == 2.0
    assert plp.percentile([float(i) for i in range(1, 21)], 95) == 19.0


@pytest.mark.parametrize(
    ("kw", "expected"),
    [
        ({"mode": "buffered", "status": 429}, None),
        ({"mode": "buffered", "status": 200, "finish_reason": "length", "completion_tokens": 8}, "complete"),
        ({"mode": "buffered", "status": 200, "finish_reason": "stop", "completion_tokens": 3}, "short"),
        ({"mode": "buffered", "status": 200, "finish_reason": None, "completion_tokens": 8}, "cut"),
        ({"mode": "buffered", "status": 200, "error": "IncompleteRead", "finish_reason": "length"}, "cut"),
        ({"mode": "streamed", "status": 200, "done_seen": True, "content_chunks": 3}, "interrupted"),
        ({"mode": "streamed", "status": 200, "finish_reason": "length", "content_chunks": 8}, "cut"),
        (
            {"mode": "streamed", "status": 200, "done_seen": True, "finish_reason": "length", "content_chunks": 8},
            "complete",
        ),
        ({"mode": "streamed", "status": 200, "done_seen": True, "finish_reason": "stop", "content_chunks": 2}, "short"),
    ],
    ids=["refused", "complete", "short", "no-finish", "error", "interrupted", "no-done", "s-complete", "s-short"],
)
def test_classify(kw: dict, expected: str | None) -> None:
    assert plp.classify(plp.Result(**kw), 8) == expected


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        (b'{"error":"Too many concurrent requests","queue_depth":4}', "concurrency"),
        (b'{"error":"Rate limit exceeded","retry_after_s":1}', "rate"),
        (b"", "other"),
        (b"[1]", "other"),
    ],
)
def test_429_reasons_follow_leader_proxy_bodies(body: bytes, reason: str) -> None:
    assert plp.reason_for_429(body) == reason


def test_the_proxy_429_bodies_still_say_what_the_harness_matches() -> None:
    source = (REPO / "src" / "maxim" / "runtime" / "leader_proxy.py").read_text()
    assert "Too many concurrent requests" in source and "Rate limit exceeded" in source


def test_the_request_id_header_is_mesh_traces() -> None:
    from maxim.models.language.mesh_trace import REQUEST_ID_HEADER

    assert plp.REQUEST_ID_HEADER == REQUEST_ID_HEADER


def test_url_normalization_and_origin() -> None:
    assert plp.normalize_base("http://m:8099") == "http://m:8099/v1"
    assert plp.normalize_base("http://m:8099/v1/") == "http://m:8099/v1"
    assert plp.same_origin("http://m:8099/v1", "http://m:8099/x")
    assert not plp.same_origin("http://m:8099/v1", "http://evil:8099/v1")


def test_latency_summary_excludes_interrupted_replies() -> None:
    rows = [
        plp.Result(mode="streamed", status=200, latency_s=2.0, klass="complete"),
        plp.Result(mode="streamed", status=200, latency_s=0.1, klass="interrupted"),
    ]
    summary = plp.summarize(rows)
    assert summary["latency_complete_p50_s"] == 2.0 and summary["latency_all200_p50_s"] == 0.1
    assert summary["interrupted"] == 1 and summary["complete"] == 1


# ── against the fake ──────────────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("mode", ["buffered", "streamed"])
def test_an_undisturbed_reply_is_complete(server, mode: str) -> None:
    fake, target = server()
    r = plp.chat(target, mode=mode, max_tokens=8)
    assert r.status == 200 and r.finish_reason == "length" and r.tokens() == 8
    assert plp.classify(r, 8) == "complete"
    assert fake.request_ids[-1].endswith(f"-plp-{target.run_id}")
    if mode == "streamed":
        assert r.done_seen and r.ttft_s is not None


def test_a_burst_past_the_cap_counts_concurrency_429s(server) -> None:
    _, target = server(cap=2, tok_s=0.01)
    results = plp.Run(target=target, plan=plp.Plan()).burst(4, "buffered", 8)
    summary = plp.summarize(results)
    assert summary["statuses"].get("429:concurrency") == 2 and summary["rate_429_concurrency"] == 0.5


def test_pre_empted_streams_are_interrupted_and_buffered_ones_queue(server) -> None:
    _, target = server(interrupt=True, tok_s=0.01)
    run = plp.Run(target=target, plan=plp.Plan())
    streamed = run.burst(3, "streamed", 20)
    for r in streamed:
        r.klass = plp.classify(r, 20)
    s = plp.summarize(streamed)
    assert s["interrupted"] >= 1 and s["short"] == 0 and s["cut"] == 0
    buffered = run.burst(3, "buffered", 20)
    for r in buffered:
        r.klass = plp.classify(r, 20)
    assert plp.summarize(buffered)["complete"] == 3


def test_a_dropped_stream_is_marked_aborted_and_the_server_sees_the_drop(server) -> None:
    fake, target = server(tok_s=0.005)
    r = plp.chat(target, mode="streamed", max_tokens=400, abort_after_chunks=3)
    assert r.aborted and r.content_chunks == 3
    assert fake.dropped.wait(10)


def test_the_per_request_deadline_holds(server) -> None:
    _, target = server(tok_s=0.05)
    target.timeout_s = 0.3
    r = plp.chat(target, mode="streamed", max_tokens=200)
    assert r.error and "deadline" in r.error and plp.classify(r, 200) == "cut"


def test_admission_holds_buffered_requests_and_reports_saturation(server) -> None:
    """Buffered holds keep their proxy slots under interrupt_requests (streams would pre-empt each other)."""
    _, target = server(cap=2, tok_s=0.01, interrupt=True)
    plan = plp.Plan(admission_cap=2, disconnect_tokens=150, admission_wait_s=15)
    adm = plp.Run(target=target, plan=plan).admission()
    assert adm["verdict"] == "saturated" and adm["one_more"]["reason_429"] == "concurrency"
    assert adm["held_requests"] == ["sent", "sent"] and adm["admitted_after_s"] is not None
    first_ok = next(p for p in adm["probes"] if p["status"] == 200)
    assert adm["admitted_after_s"] == first_ok["sent_s"] <= first_ok["done_s"]


def test_admission_reports_not_saturated_when_the_attested_cap_is_too_low(server) -> None:
    _, target = server(cap=8, tok_s=0.01)
    plan = plp.Plan(admission_cap=2, disconnect_tokens=50, admission_wait_s=5)
    assert plp.Run(target=target, plan=plan).admission()["verdict"] == "not_saturated"


def test_the_deadline_keeps_the_partial_cell(server) -> None:
    _, target = server()
    saves = []
    run = plp.Run(
        target=target,
        plan=plp.Plan(levels=(1,), rounds=5, max_tokens=4, deadline_s=0),
        checkpoint=lambda: saves.append(1),
    )
    report: dict = {}
    run.load(report)
    assert report["stopped_at_deadline"] is True and report["cells"][0]["partial"] is True and saves


def test_code_under_test_tells_a_proxy_from_a_bare_server(server) -> None:
    _, bare = server()
    _, proxy = server(proxy=True)
    assert plp.code_under_test(bare)["is_leader_proxy"] is False
    cut = plp.code_under_test(proxy)
    assert cut["is_leader_proxy"] is True and cut["remote_version"] == "9.9.9" and cut["remote_git_hash"] is None
    assert cut["source"] == "self-reported" and "operator_attested" not in cut


# ── the refusals ──────────────────────────────────────────────────────────────────────────────────────────────────


def test_loopback_unspecified_and_unresolvable_are_local() -> None:
    assert plp.is_local_host("127.0.0.1") and plp.is_local_host("localhost") and plp.is_local_host("0.0.0.0")
    assert not plp.is_local_host("192.0.2.1")  # TEST-NET-1, held by no interface


def test_an_unresolvable_host_counts_as_local(monkeypatch) -> None:
    def fail(*a: Any, **k: Any) -> Any:
        raise socket.gaierror("no such host")

    monkeypatch.setattr(plp.socket, "getaddrinfo", fail)
    assert plp.is_local_host("no-such-host.invalid")  # fail closed


def test_an_address_of_another_interface_is_local() -> None:
    """The Tailscale case: an address this box holds that is not loopback and not its hostname's."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("192.0.2.1", 9))  # picks the outbound interface; sends nothing
        except OSError:
            pytest.skip("no IPv4 route on this box")
        own = s.getsockname()[0]
    if own.startswith("127."):
        pytest.skip("only loopback here")
    assert plp.is_local_host(own)


def test_plan_sends_nothing(capsys) -> None:
    assert plp.main(["--plan", "--out", "/nonexistent/never-written.json"]) == 0
    assert "requests" in capsys.readouterr().out


def test_a_local_target_is_refused_without_allow_local(server, tmp_path: Path, no_config, capsys) -> None:
    _, target = server(proxy=True)
    out = tmp_path / "r.json"
    assert plp.main(["--url", target.base, "--no-auth", "--out", str(out)]) == 2
    assert "no-harness-on-leader" in capsys.readouterr().err and not out.exists()


def test_the_mesh_key_goes_only_to_the_configured_origin(monkeypatch, tmp_path: Path, capsys) -> None:
    monkeypatch.setattr(plp, "target_from_config", lambda: ("http://mini:8099/v1", "KEY", None))
    assert plp.main(["--url", "http://elsewhere:8099/v1", "--out", str(tmp_path / "r.json")]) == 2
    assert "mesh key goes only there" in capsys.readouterr().err
    args = plp._parse(["--url", "http://mini:8099", "--out", "x"])
    target = plp._resolve_target(args)
    assert isinstance(target, plp.Target) and target.key == "KEY" and target.base == "http://mini:8099/v1"


def test_a_non_proxy_target_is_refused(server, tmp_path: Path, no_config, monkeypatch, capsys) -> None:
    _, target = server()
    monkeypatch.setattr(plp, "is_local_host", lambda host: False)
    out = tmp_path / "r.json"
    assert plp.main(["--url", target.base, "--no-auth", "--out", str(out), "--attest-no-other-clients"]) == 2
    err = capsys.readouterr().err
    assert "not a LeaderProxy" in err and "answered 404" in err and not out.exists()


def test_a_rig_run_needs_the_no_other_clients_attestation(server, tmp_path: Path, no_config, monkeypatch, capsys):
    _, target = server(proxy=True)
    monkeypatch.setattr(plp, "is_local_host", lambda host: False)
    out = tmp_path / "r.json"
    assert plp.main(["--url", target.base, "--no-auth", "--out", str(out)]) == 2
    assert "--attest-no-other-clients" in capsys.readouterr().err and not out.exists()


def test_request_ids_are_unique_in_the_first_8_characters() -> None:
    target = plp.Target(base="http://x/v1", key=None)
    ids = [target.headers()[plp.REQUEST_ID_HEADER][:8] for _ in range(500)]
    assert len(set(ids)) == 500


def test_a_run_stopped_at_the_deadline_is_incomplete(server, tmp_path: Path, no_config, capsys) -> None:
    _, target = server(proxy=True, tok_s=0.001)
    out = tmp_path / "r.json"
    argv = [
        "--url",
        target.base,
        "--no-auth",
        "--allow-local",
        "--out",
        str(out),
        "--levels",
        "1",
        "--rounds",
        "2",
        "--max-tokens",
        "4",
        "--deadline-s",
        "0",
        "--pause-s",
        "0.01",
    ]
    assert plp.main(argv) == 4
    report = json.loads(out.read_text())
    assert report["complete"] is False and report["stopped_at_deadline"] is True
    assert "CAVEAT: INCOMPLETE" in capsys.readouterr().out


def test_a_deadline_inside_the_disconnect_phase_marks_the_run_incomplete(server) -> None:
    _, target = server(tok_s=0.001)
    run = plp.Run(target=target, plan=plp.Plan(disconnect_trials=3, pause_s=0.01, deadline_s=0.5))
    run.started -= 0.45  # the load is over; the deadline falls inside the trials
    disc = run.disconnect()
    assert disc["stopped_at_deadline"] is True


def test_a_probe_that_times_out_queued_counts_as_admitted(server, monkeypatch) -> None:
    _, target = server(cap=2, tok_s=0.01)
    run = plp.Run(target=target, plan=plp.Plan(admission_cap=2, disconnect_tokens=100, admission_wait_s=10))
    calls = []
    real = run.probe

    def probe():
        r = real()
        calls.append(r.status)
        if len(calls) > 1 and r.status == 200:  # the first admitted probe: pretend its reply timed out
            return plp.Result(mode="buffered", status=None, error="TimeoutError: timed out")
        return r

    monkeypatch.setattr(run, "probe", probe)
    adm = run.admission()
    assert adm["admitted_after_s"] is not None and adm["probes"][-1]["status"] is None


@pytest.mark.parametrize(
    ("kw", "admitted"),
    [
        ({"status": 200}, True),
        ({"status": 502}, True),
        ({"status": 429}, False),
        ({"status": 401}, False),
        ({"status": None, "error": "TimeoutError: timed out"}, True),
        ({"status": None, "error": "ConnectionRefusedError: [Errno 61] Connection refused"}, False),
        ({"status": None, "error": "connect: TimeoutError: timed out"}, False),
    ],
)
def test_probe_admitted(kw: dict, admitted: bool) -> None:
    assert plp.probe_admitted(plp.Result(mode="buffered", **kw)) is admitted


def test_a_dead_proxy_after_the_drop_is_probe_failed_not_admitted(server, monkeypatch) -> None:
    _, target = server(cap=2, tok_s=0.01)
    run = plp.Run(target=target, plan=plp.Plan(admission_cap=2, disconnect_tokens=100, admission_wait_s=5))
    real = run.probe
    calls = []

    def probe():
        calls.append(1)
        if len(calls) == 1:
            return real()  # the one-more check, while the cap is full
        return plp.Result(mode="buffered", error="ConnectionRefusedError: [Errno 61] Connection refused")

    monkeypatch.setattr(run, "probe", probe)
    adm = run.admission()
    assert adm["verdict"] == "probe_failed" and adm["admitted_after_s"] is None


def test_an_unattested_cap_is_not_recorded_as_attested(server, tmp_path: Path, no_config) -> None:
    _, target = server(proxy=True, tok_s=0.001)
    out = tmp_path / "r.json"
    argv = [
        "--url",
        target.base,
        "--no-auth",
        "--allow-local",
        "--out",
        str(out),
        "--levels",
        "1",
        "--rounds",
        "1",
        "--max-tokens",
        "4",
        "--deadline-s",
        "0",
    ]
    plp.main(argv)
    report = json.loads(out.read_text())
    assert report["operator_attested"]["admission_cap"] == "not attested" and report["plan"]["admission_cap"] == 4
    caveats = plp.summary_caveats(report)
    assert any("admission cap not attested" in c for c in caveats)
    assert any("no-other-clients NOT attested" in c for c in caveats)


def test_a_dry_run_against_the_fake_writes_a_stamped_report(server, tmp_path: Path, no_config) -> None:
    _, target = server(cap=4, tok_s=0.001, proxy=True)
    out = tmp_path / "r.json"
    argv = [
        "--url",
        target.base,
        "--no-auth",
        "--allow-local",
        "--out",
        str(out),
        "--levels",
        "1,2",
        "--rounds",
        "1",
        "--max-tokens",
        "4",
        "--disconnect-tokens",
        "50",
        "--admission-cap",
        "4",
        "--disconnect-trials",
        "1",
        "--pause-s",
        "0.01",
        "--admission-wait-s",
        "5",
    ]
    assert plp.main(argv) == 0
    report = json.loads(out.read_text())
    assert report["_format_version"] == "1.0" and report["kind"] == "peer_load_probe" and report["complete"]
    assert report["harness_provenance"]["harness_family"] == "in_process"
    assert report["code_under_test"]["is_leader_proxy"] is True
    assert report["operator_attested"]["interrupt_requests"] == "unknown"
    assert report["operator_attested"]["source"] == "operator-attested"
    assert report["operator_attested"]["admission_cap"] == 4
    assert [c["concurrency"] for c in report["load"]["cells"]] == [1, 2, 1, 2]
    assert not any(c["partial"] for c in report["load"]["cells"]) and report["stopped_at_deadline"] is False
    assert report["disconnect"]["admission"]["verdict"] in ("saturated", "not_saturated")


def test_main_marks_a_deadline_inside_the_disconnect_phase_incomplete(server, tmp_path: Path, no_config, monkeypatch):
    _, target = server(proxy=True, tok_s=0.001)
    monkeypatch.setattr(
        plp.Run,
        "disconnect",
        lambda self: {"stopped_at_deadline": True, "trials": [], "idle_probe_p50_s": None, "admission": None},
    )
    out = tmp_path / "r.json"
    argv = [
        "--url",
        target.base,
        "--no-auth",
        "--allow-local",
        "--out",
        str(out),
        "--levels",
        "1",
        "--rounds",
        "1",
        "--max-tokens",
        "4",
        "--pause-s",
        "0.01",
    ]
    assert plp.main(argv) == 4
    report = json.loads(out.read_text())
    assert report["complete"] is False and report["stopped_at_deadline"] is True


def test_a_connect_failure_is_tagged() -> None:
    import socket as _s

    with _s.socket() as srv:
        srv.bind(("127.0.0.1", 0))
        port = srv.getsockname()[1]
    r = plp.chat(plp.Target(base=f"http://127.0.0.1:{port}/v1", key=None, timeout_s=2), mode="buffered", max_tokens=1)
    assert r.error and r.error.startswith("connect: ") and not plp.probe_admitted(r)


@pytest.mark.parametrize(
    "one_more",
    [
        {"status": None, "error": "connect: ConnectionRefusedError: refused"},
        {"status": 401},
        {"status": 429, "reason_429": "rate"},
    ],
)
def test_a_one_more_that_says_nothing_about_the_cap_is_probe_failed(server, monkeypatch, one_more: dict) -> None:
    _, target = server(cap=2, tok_s=0.01)
    run = plp.Run(target=target, plan=plp.Plan(admission_cap=2, disconnect_tokens=100, admission_wait_s=5))
    real = run.probe
    calls = []

    def probe():
        calls.append(1)
        return plp.Result(mode="buffered", **one_more) if len(calls) == 1 else real()

    monkeypatch.setattr(run, "probe", probe)
    adm = run.admission()
    assert adm["verdict"] == "probe_failed" and adm["admitted_after_s"] is None and adm["probes"] == []


@pytest.mark.parametrize("reason", ["rate", "other"])
def test_a_non_concurrency_429_after_the_drop_is_probe_failed(server, monkeypatch, reason: str) -> None:
    _, target = server(cap=2, tok_s=0.01)
    run = plp.Run(target=target, plan=plp.Plan(admission_cap=2, disconnect_tokens=100, admission_wait_s=5))
    real = run.probe
    calls = []

    def probe():
        calls.append(1)
        if len(calls) == 1:
            return real()  # the one-more, while the cap is full: a concurrency 429
        return plp.Result(mode="buffered", status=429, reason_429=reason)

    monkeypatch.setattr(run, "probe", probe)
    adm = run.admission()
    assert adm["verdict"] == "probe_failed" and len(adm["probes"]) == 1
