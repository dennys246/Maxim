"""scripts/peer_load_probe.py (release_1_3_5.md line 6 item 1) against an in-process fake OpenAI server.

The fake has one generation slot (llama_cpp.server without parallel slots) behind an admission cap that answers 429
past ``cap`` concurrent requests (LeaderProxy's ``_check_admission``), and an ``interrupt`` switch: a new request cuts
the running reply short with ``finish_reason: "stop"``, the #1609 shape. No real LLM, no network beyond loopback.
"""

from __future__ import annotations

import importlib.util
import json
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
    def __init__(self, *, cap: int = 4, interrupt: bool = False, tok_s: float = 0.002) -> None:
        self.cap, self.interrupt, self.tok_s = cap, interrupt, tok_s
        self.admitted = 0
        self.lock = threading.Lock()
        self.slot = threading.Lock()
        self.generation = 0  # bumped by each new request when interrupt is on
        self.orphan_tokens_after_drop = 0
        self.dropped = threading.Event()


def _handler(fake: _Fake):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a: Any) -> None:
            pass

        def do_GET(self) -> None:
            body = json.dumps({"data": [{"id": "fake-model"}]}).encode()
            self.send_response(200 if self.path.endswith("/models") else 404)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            with fake.lock:
                if fake.admitted >= fake.cap:
                    self.send_response(429)
                    self.send_header("Retry-After", "1")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                fake.admitted += 1
                fake.generation += 1
                mine = fake.generation
            try:
                self._serve(req, mine)
            finally:
                with fake.lock:
                    fake.admitted -= 1

        def _serve(self, req: dict, mine: int) -> None:
            n = int(req["max_tokens"])
            with fake.slot if not fake.interrupt else _nullctx():
                produced, finish = 0, "length"
                pieces = []
                for _ in range(n):
                    if fake.interrupt and fake.generation != mine:
                        finish = "stop"
                        break
                    time.sleep(fake.tok_s)
                    produced += 1
                    pieces.append("one ")
                if not req.get("stream"):
                    body = json.dumps(
                        {
                            "choices": [{"message": {"content": "".join(pieces)}, "finish_reason": finish}],
                            "usage": {"completion_tokens": produced},
                        }
                    ).encode()
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                try:
                    for i, piece in enumerate(pieces):
                        last = i == len(pieces) - 1
                        event = {"choices": [{"delta": {"content": piece}, "finish_reason": finish if last else None}]}
                        self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())
                        self.wfile.flush()
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except OSError:
                    fake.dropped.set()
                self.close_connection = True

    return H


class _nullctx:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *a: Any) -> None:
        return None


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


# ── pure helpers ──────────────────────────────────────────────────────────────────────────────────────────────────


def test_percentile_is_nearest_rank() -> None:
    assert plp.percentile([], 50) is None
    assert plp.percentile([3.0, 1.0, 2.0], 50) == 2.0
    assert plp.percentile([float(i) for i in range(1, 21)], 95) == 19.0


@pytest.mark.parametrize(
    ("kw", "baseline", "expected"),
    [
        ({"status": 429}, 8, None),
        ({"status": 200, "finish_reason": "length", "completion_tokens": 8}, 8, "complete"),
        ({"status": 200, "finish_reason": "stop", "completion_tokens": 3}, 8, "short"),
        ({"status": 200, "finish_reason": None, "completion_tokens": 8}, 8, "cut"),
        ({"status": 200, "error": "IncompleteRead", "finish_reason": "length"}, 8, "cut"),
    ],
)
def test_classify_buffered(kw: dict, baseline: int, expected: str | None) -> None:
    assert plp.classify(plp.Result(mode="buffered", **kw), baseline) == expected


def test_a_stream_without_done_is_cut_even_with_a_finish_reason() -> None:
    r = plp.Result(mode="streamed", status=200, finish_reason="length", content_chunks=8, done_seen=False)
    assert plp.classify(r, 8) == "cut"
    r.done_seen = True
    assert plp.classify(r, 8) == "complete"


# ── against the fake ──────────────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("mode", ["buffered", "streamed"])
def test_an_undisturbed_reply_is_complete(server, mode: str) -> None:
    _, target = server()
    r = plp.chat(target, mode=mode, max_tokens=8)
    assert r.status == 200 and r.finish_reason == "length" and r.tokens() == 8
    assert plp.classify(r, 8) == "complete"
    if mode == "streamed":
        assert r.done_seen and r.ttft_s is not None


def test_a_burst_past_the_cap_counts_429s(server) -> None:
    _, target = server(cap=2, tok_s=0.01)
    run = plp.Run(target=target, plan=plp.Plan())
    results = run.burst(4, "buffered", 8)
    summary = plp.summarize(results)
    assert summary["statuses"].get("429") == 2 and summary["rate_429"] == 0.5
    assert summary["latency_p50_s"] is not None


def test_interruption_shows_as_short_replies(server) -> None:
    _, target = server(interrupt=True, tok_s=0.01)
    run = plp.Run(target=target, plan=plp.Plan())
    results = run.burst(3, "streamed", 20)
    for r in results:
        r.klass = plp.classify(r, 20)
    assert plp.summarize(results)["short"] >= 1


def test_a_dropped_stream_is_marked_aborted_and_the_server_sees_the_drop(server) -> None:
    fake, target = server(tok_s=0.005)
    r = plp.chat(target, mode="streamed", max_tokens=400, abort_after_chunks=3)
    assert r.aborted and r.content_chunks == 3
    assert fake.dropped.wait(10)


def test_the_full_run_writes_every_section(server, tmp_path: Path) -> None:
    _, target = server(cap=2, tok_s=0.001)
    plan = plp.Plan(
        levels=(1, 2),
        rounds=1,
        max_tokens=6,
        disconnect_tokens=200,
        disconnect_trials=1,
        admission_cap=2,
        admission_wait_s=5,
        pause_s=0.01,
    )
    run = plp.Run(target=target, plan=plan)
    load = run.load()
    disc = run.disconnect()
    assert [(c["mode"], c["concurrency"]) for c in load["cells"]] == [
        ("buffered", 1),
        ("buffered", 2),
        ("streamed", 1),
        ("streamed", 2),
    ]
    assert all(c["baseline_tokens"] == 6 for c in load["cells"])
    assert disc["idle_probe_p50_s"] is not None and len(disc["trials"]) == 1
    assert disc["admission"]["admitted_after_s"] is not None
    plp.print_summary({"load": load, "disconnect": disc})


def test_the_deadline_stops_the_load(server) -> None:
    _, target = server()
    run = plp.Run(target=target, plan=plp.Plan(levels=(1,), rounds=5, max_tokens=4, deadline_s=0))
    assert run.load().get("stopped_at_deadline") is True


# ── the refusals ──────────────────────────────────────────────────────────────────────────────────────────────────


def test_loopback_is_local(monkeypatch) -> None:
    monkeypatch.setattr(plp.socket, "gethostname", lambda: "localhost")  # no DNS lookup of this box's name in tests
    assert plp.is_local_host("127.0.0.1") and plp.is_local_host("localhost")
    assert not plp.is_local_host("192.0.2.1")  # TEST-NET-1, held by no interface


def test_plan_sends_nothing(capsys) -> None:
    assert plp.main(["--plan", "--out", "/nonexistent/never-written.json"]) == 0
    assert "requests" in capsys.readouterr().out


def test_a_local_target_is_refused_without_allow_local(server, tmp_path: Path, monkeypatch, capsys) -> None:
    _, target = server()
    monkeypatch.setattr(plp, "target_from_config", lambda: ("", None, None))
    out = tmp_path / "r.json"
    assert plp.main(["--url", target.base, "--no-auth", "--out", str(out)]) == 2
    assert "no-harness-on-leader" in capsys.readouterr().err and not out.exists()


def test_a_dry_run_against_the_fake_writes_a_stamped_report(server, tmp_path: Path, monkeypatch) -> None:
    _, target = server(cap=4, tok_s=0.001)
    monkeypatch.setattr(plp, "target_from_config", lambda: ("", None, None))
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
    ]
    assert plp.main(argv) == 0
    report = json.loads(out.read_text())
    assert report["_format_version"] == "1.0" and report["kind"] == "peer_load_probe"
    assert report["provenance"]["harness_family"] == "in_process"
    assert report["remote"]["models"]["status"] == 200
    assert report["target"] == {"local": True, "authenticated": False, "model": None}
    assert report["disconnect"]["admission"] is not None
