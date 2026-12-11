#!/usr/bin/env python3
"""Line 6 item 1 (release_1_3_5.md): measure a peer leader's proxy under concurrent load, without changing it.

What it measures, against ``<url>/chat/completions`` (the leader's ``LeaderProxy`` on :8099; a bare
``llama_cpp.server`` only for the local dry run):

- **Load:** bursts of 1, 2, 4 and 8 simultaneous requests, buffered and streamed. Per cell: the 429 rate split by
  cause (the proxy's concurrency cap vs its per-IP rate limiter), other statuses, p50/p95 latency of complete replies
  and of all 200s, time to first content, and the reply classes below. A c=1 cell has n=``--rounds``, so its p95 is
  its maximum.
- **Reply classes.** Every request asks for the same long, deterministic answer (temperature 0, a fixed seed) capped
  at ``--max-tokens``; a concurrency-1 reference request per mode gives the baseline token count.
  ``complete``: a finish_reason and the baseline's tokens. ``short``: a finish_reason but fewer tokens.
  ``interrupted``: a stream that ended with ``[DONE]`` and no finish_reason, which is how llama-cpp-python 0.3.36
  ends a stream another request pre-empted (``interrupt_requests``, #1609; ``server/app.py::get_event_publisher``).
  ``cut``: a broken connection or a body with no ``[DONE]``. Buffered requests are not pre-empted: they queue on the
  server's lock, so buffered load shows up as latency, not truncation. Since #1609 the server Maxim spawns runs with
  ``--interrupt_requests false``, so a streamed request queues too: against a leader on that code ``interrupted``
  should read 0 and concurrency shows up as latency (the 2026-12-02 baseline was measured before it).
- **Client disconnect** (does the upstream keep generating?): (a) the idle latency of a 1-token probe; (b) a streamed
  request is dropped after its first content arrives and the probe is sent at once; a probe far slower than idle means
  the orphan kept the slot; (c) ``--admission-cap`` buffered requests are sent and never read, a one-more request
  checks that the cap is really full (it must get the concurrency 429), the held requests are dropped, and probes
  poll until one is admitted: how long dropped clients keep holding the cap. Caveats, stated in the report too:
  while ``interrupt_requests`` is on, a new request pre-empts a running stream, so a fast probe in (b) does not prove
  the orphan stopped; (c) reports ``not_saturated`` when the one-more request was admitted, and ``probe_failed``
  (the run is then incomplete) when a probe after the drop never reached admission (refused, 401, connect failure).

**Timing through LeaderProxy is the proxy's, not llama's.** The proxy relays a stream in ~16 KiB batches (#1890), so
"time to first content" through it is about the time to ~70 tokens, and a dropped client is noticed one batch late.
Each request's ``X-Maxim-Proxy-Ms`` (time to upstream headers: the whole generation when buffered, ~0 when
streamed), ``X-Maxim-Server-Ms`` (llama's ``openai-processing-ms``) and ``X-Maxim-Queue-Depth`` headers are kept raw,
not interpreted. Before #1609 the queue depth read an in-process lane counter the proxy did not feed (always 0) and a
429 carried none; since #1609 it is the proxy's own count of requests forwarded upstream and not yet finished, and a
429 carries it too.

What it changes on the leader: nothing persisted. Its requests land in the proxy's in-memory request log and lane
metrics, and every chat request takes llama's lock (and, before #1609, so did ``/models``; since #1609 the proxy
answers ``/models`` itself and requests queue rather than pre-empt), so the leader must have **no other clients**
during the run: another peer's traffic would pre-empt the harness's streams (or, since #1609, queue with them), and
the harness's would affect theirs. It never calls ``/v1/debug/ping``, which probes upstream. Each request carries an ``X-Maxim-Request-Id`` whose
first 8 characters (what the proxy's log lines keep) are unique per request, so those lines join to the report; the
proxy's admission-429 log line carries no id (join those by time).

It refuses a target on this machine unless ``--allow-local`` (the dry run), because a load harness on the leader box
measures its own contention (docs/lessons/no-harness-on-leader-machine.md), and a target that is not a LeaderProxy
unless ``--allow-local``: the 429 and admission numbers mean nothing without the proxy.

The report (``--out``, JSON, rewritten atomically after every phase and cell, ``"complete": false`` until the end)
holds the harness's own provenance (``_provenance.in_process_code_provenance``: the imported ``maxim`` must be this
repo's ``src``) and, separately, what the code under test says about itself (self-reported) and what the operator
attests (``--attest-*``; the leader exposes none of these). It holds the leader's model path: keep the raw report out
of the public repo; the numbers go into the release plan as #1609's baseline by hand.

It uses ``http.client``, not ``maxim.utils.http``, on purpose: it needs per-chunk reads and a hard socket drop, and
the instrument should not share the client stack of the system it measures.

Usage (the rig window, from the laptop, with ``maxim peer connect`` already done)::

    export PYTHONPATH="$PWD/src"
    python scripts/peer_load_probe.py --out /tmp/peer_load.json --attest-no-other-clients

Dry run against a local server (no auth)::

    python scripts/peer_load_probe.py --url http://127.0.0.1:8111/v1 --no-auth --allow-local --out /tmp/dry.json

``--plan`` prints what would be sent and a run-time estimate, and sends nothing.
"""

from __future__ import annotations

import argparse
import http.client
import ipaddress
import json
import socket
import statistics
import struct
import sys
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

REPO_ROOT = Path(__file__).resolve().parent.parent
CONCURRENCY_LEVELS = (1, 2, 4, 8)
MODES = ("buffered", "streamed")
CLASSES = ("complete", "short", "interrupted", "cut")
PROMPT = (
    "Count upward from 1 in English words, one number per line, with no other text. Do not stop until you are told to."
)
SEED = 1609
CONNECT_TIMEOUT_S = 15.0
PROXY_HEADERS = ("X-Maxim-Proxy-Ms", "X-Maxim-Server-Ms", "X-Maxim-Queue-Depth")
REQUEST_ID_HEADER = "X-Maxim-Request-Id"  # == maxim.models.language.mesh_trace.REQUEST_ID_HEADER (pinned by a test)
_PARSE_ERRORS = (OSError, http.client.HTTPException, ValueError, TypeError, AttributeError, KeyError)


# ── one request ──────────────────────────────────────────────────────────────────────────────────────────────────


@dataclass
class Target:
    """Where requests go: ``base`` is the ``.../v1`` URL, ``key`` the bearer token (None for a keyless server)."""

    base: str
    key: str | None
    model: str | None = None
    timeout_s: float = 300.0  # per request, wall clock (keepalive bytes do not extend it)
    run_id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    _seq: Any = field(default_factory=lambda: iter(range(1, 10**9)))
    _seq_lock: Any = field(default_factory=threading.Lock)

    def split(self) -> tuple[str, str, int, str]:
        parts = urlsplit(self.base)
        scheme = parts.scheme or "http"
        port = parts.port or (443 if scheme == "https" else 80)
        return scheme, parts.hostname or "", port, parts.path.rstrip("/")

    def headers(self) -> dict[str, str]:
        with self._seq_lock:
            n = next(self._seq)
        out = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            REQUEST_ID_HEADER: f"{n:04x}{self.run_id[:4]}-plp-{self.run_id}",  # the proxy logs [:8]: unique per request
        }
        if self.key:
            out["Authorization"] = f"Bearer {self.key}"
        return out

    def connection(self, timeout: float | None = None) -> http.client.HTTPConnection:
        scheme, host, port, _ = self.split()
        cls = http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection
        return cls(host, port, timeout=timeout or self.timeout_s)


@dataclass
class Result:
    """One request's outcome. Times are seconds from the request being sent."""

    mode: str
    request_id: str | None = None
    status: int | None = None
    latency_s: float | None = None
    ttft_s: float | None = None  # first content as the client received it (through the proxy: its relay batching)
    finish_reason: str | None = None
    completion_tokens: int | None = None  # buffered ``usage``; llama-cpp-python 0.3.36 sends none when streaming
    content_chunks: int = 0  # streamed: content-bearing deltas (llama.cpp sends about one per token)
    done_seen: bool = False  # streamed: the ``[DONE]`` sentinel arrived
    aborted: bool = False  # the harness dropped the connection on purpose
    error: str | None = None
    error_body: str | None = None  # the first bytes of a non-200 body
    reason_429: str | None = None  # concurrency / rate / other
    proxy: dict[str, str] = field(default_factory=dict)  # X-Maxim-* timing headers
    klass: str | None = None  # see CLASSES, set by classify()

    def tokens(self) -> int | None:
        if self.completion_tokens is not None:
            return self.completion_tokens
        return self.content_chunks if self.mode == "streamed" else None


def _body(target: Target, *, max_tokens: int, stream: bool) -> bytes:
    payload: dict[str, Any] = {
        "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "seed": SEED,
        "stream": stream,
    }
    if target.model:
        payload["model"] = target.model
    return json.dumps(payload).encode()


def reason_for_429(body: bytes) -> str:
    """LeaderProxy's two 429s (``_ProxyHandler._check_admission``): the concurrency cap and the per-IP limiter."""
    try:
        error = str(json.loads(body or b"{}").get("error", ""))
    except (ValueError, AttributeError):
        return "other"
    if "concurrent" in error.lower():
        return "concurrency"
    if "rate limit" in error.lower():
        return "rate"
    return "other"


def chat(target: Target, *, mode: str, max_tokens: int, abort_after_chunks: int | None = None) -> Result:
    """Send one chat completion and read it to the end, or drop the connection after ``abort_after_chunks``
    content chunks (streamed only). Never raises: a transport or parse failure is the result's ``error``."""
    stream = mode == "streamed"
    headers = target.headers()
    result = Result(mode=mode, request_id=headers[REQUEST_ID_HEADER])
    _, _, _, path = target.split()
    conn = target.connection()
    t0 = time.monotonic()
    try:
        conn.timeout = min(CONNECT_TIMEOUT_S, target.timeout_s)  # a black-holed leader fails fast, labelled
        conn.connect()
        if conn.sock is not None:
            conn.sock.settimeout(target.timeout_s)
    except OSError as exc:  # never reached the server: tagged, so a connect timeout is not read as a queued one
        result.error = f"connect: {type(exc).__name__}: {exc}"[:300]
        result.latency_s = round(time.monotonic() - t0, 4)
        conn.close()
        return result
    try:
        conn.request(
            "POST",
            f"{path}/chat/completions",
            body=_body(target, max_tokens=max_tokens, stream=stream),
            headers=headers,
        )
        resp = conn.getresponse()
        result.status = resp.status
        result.proxy = {h: v for h in PROXY_HEADERS if (v := resp.getheader(h)) is not None}
        if resp.status != 200:
            body = resp.read()
            result.error_body = body[:300].decode("utf-8", "replace")
            if resp.status == 429:
                result.reason_429 = reason_for_429(body)
        elif stream:
            _read_stream(resp, result, t0, abort_after_chunks, deadline=t0 + target.timeout_s, conn=conn)
        else:
            _read_buffered(resp, result)
    except _PARSE_ERRORS as exc:
        result.error = f"{type(exc).__name__}: {exc}"[:300]
    finally:
        result.latency_s = round(time.monotonic() - t0, 4)
        if result.aborted:
            _drop(conn)
        conn.close()
    return result


def _read_buffered(resp: http.client.HTTPResponse, result: Result) -> None:
    data = json.loads(resp.read() or b"{}")
    choice = (data.get("choices") or [{}])[0]
    result.finish_reason = choice.get("finish_reason")
    usage = data.get("usage") or {}
    if isinstance(usage.get("completion_tokens"), int):
        result.completion_tokens = usage["completion_tokens"]


def _read_stream(
    resp: http.client.HTTPResponse,
    result: Result,
    t0: float,
    abort_after: int | None,
    *,
    deadline: float,
    conn: http.client.HTTPConnection | None = None,
) -> None:
    while True:
        if time.monotonic() > deadline:
            result.error = "request deadline passed (keepalive bytes kept the read open)"
            result.aborted = True
            return
        raw = resp.readline()
        if not raw:
            return  # the body ended; done_seen tells whether it ended cleanly
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue  # blank separators, ``: keepalive`` / ``: ping`` comments
        data = line[5:].strip()
        if data == "[DONE]":
            result.done_seen = True
            if conn is not None and conn.sock is not None:  # the drain is under the request's deadline too
                conn.sock.settimeout(max(0.1, deadline - time.monotonic()))
            resp.read()  # drain the chunked terminator, so the close is a clean FIN, not an RST
            return
        event = json.loads(data)
        usage = event.get("usage") or {}
        if isinstance(usage.get("completion_tokens"), int):
            result.completion_tokens = usage["completion_tokens"]
        for choice in event.get("choices") or []:
            if (choice.get("delta") or {}).get("content"):
                if result.ttft_s is None:
                    result.ttft_s = round(time.monotonic() - t0, 4)
                result.content_chunks += 1
            if choice.get("finish_reason"):
                result.finish_reason = choice["finish_reason"]
        if abort_after is not None and result.content_chunks >= abort_after:
            result.aborted = True
            return


def _drop(conn: http.client.HTTPConnection) -> None:
    """Close the socket hard (RST rather than a polite FIN where the OS allows), as a killed client would."""
    sock = conn.sock
    if sock is None:
        return
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
    except OSError as exc:  # the polite close still happens in the caller's close()
        print(f"  (SO_LINGER not set: {exc})", file=sys.stderr)


# ── classification and summaries ─────────────────────────────────────────────────────────────────────────────────


def classify(result: Result, baseline_tokens: int | None) -> str | None:
    """One of CLASSES for a 200 reply; None for a refused or failed one."""
    if result.status != 200:
        return None
    if result.error:
        return "cut"
    if result.mode == "streamed":
        if not result.done_seen:
            return "cut"
        if not result.finish_reason:
            return "interrupted"
    elif not result.finish_reason:
        return "cut"
    tokens = result.tokens()
    if baseline_tokens is not None and tokens is not None and tokens < baseline_tokens:
        return "short"
    return "complete"


def probe_admitted(r: Result) -> bool:
    """Whether the proxy admitted a probe: any HTTP answer but a 429 or an auth refusal (401/403 come before the
    admission check; a 502/504 comes after it), or a client timeout after the request was sent (it queued behind
    held requests). A refused, reset or timed-out connect (``chat`` tags it ``connect:``) never reached admission."""
    if r.status is not None:
        return r.status not in (429, 401, 403)
    return bool(r.error and r.error.startswith(("TimeoutError", "timeout")))


def percentile(values: list[float], q: float) -> float | None:
    """Nearest-rank percentile (q in 0..100); None for no values."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, min(len(ordered), int(-(-q * len(ordered) // 100))))
    return round(ordered[rank - 1], 4)


def _status_key(r: Result) -> str:
    if r.status is None:
        return "transport_error"
    if r.status == 429:
        return f"429:{r.reason_429 or 'other'}"
    return str(r.status)


def summarize(results: list[Result]) -> dict[str, Any]:
    ok = [r for r in results if r.status == 200]
    complete = [r for r in ok if r.klass == "complete"]
    statuses: dict[str, int] = {}
    for r in results:
        statuses[_status_key(r)] = statuses.get(_status_key(r), 0) + 1
    finish: dict[str, int] = {}
    for r in ok:
        finish[str(r.finish_reason)] = finish.get(str(r.finish_reason), 0) + 1
    tokens = [t for t in (r.tokens() for r in ok) if t is not None]

    def times(rows: list[Result], attr: str) -> list[float]:
        return [v for v in (getattr(r, attr) for r in rows) if v is not None]

    n429 = sum(v for k, v in statuses.items() if k.startswith("429:"))
    return {
        "n": len(results),
        "statuses": statuses,
        "rate_429": round(n429 / len(results), 4) if results else None,
        "rate_429_concurrency": round(statuses.get("429:concurrency", 0) / len(results), 4) if results else None,
        "latency_complete_p50_s": percentile(times(complete, "latency_s"), 50),
        "latency_complete_p95_s": percentile(times(complete, "latency_s"), 95),
        "latency_all200_p50_s": percentile(times(ok, "latency_s"), 50),
        "latency_all200_p95_s": percentile(times(ok, "latency_s"), 95),
        "ttft_complete_p50_s": percentile(times(complete, "ttft_s"), 50),
        "ttft_complete_p95_s": percentile(times(complete, "ttft_s"), 95),
        **{k: sum(r.klass == k for r in ok) for k in CLASSES},
        "finish_reasons": finish,
        "tokens_min": min(tokens) if tokens else None,
        "tokens_median": statistics.median(tokens) if tokens else None,
        "tokens_max": max(tokens) if tokens else None,
    }


# ── the run ──────────────────────────────────────────────────────────────────────────────────────────────────────


@dataclass
class Plan:
    levels: tuple[int, ...] = CONCURRENCY_LEVELS
    rounds: int = 3
    max_tokens: int = 128
    disconnect_tokens: int = 512
    disconnect_trials: int = 3
    admission_cap: int = 4
    admission_wait_s: float = 240.0  # dropped buffered requests may hold the cap for their whole generation
    deadline_s: float = 1500.0
    pause_s: float = 2.0

    def request_count(self) -> int:
        cells = sum(self.levels) * self.rounds * len(MODES)
        disconnect = 3 + self.disconnect_trials * 2 + self.admission_cap + 1
        return cells + len(MODES) + disconnect  # admission probes come on top, bounded by admission_wait_s

    def estimate_s(self, tok_s: float) -> float:
        """Rough wall time on a one-sequence server at ``tok_s``: every admitted request's tokens run in series."""
        reply_s = self.max_tokens / tok_s
        cells = sum(min(c, self.admission_cap) for c in self.levels) * self.rounds * len(MODES) * reply_s
        pauses = len(self.levels) * self.rounds * len(MODES) * self.pause_s
        held = self.admission_cap * self.disconnect_tokens / tok_s  # the held requests generate in series
        disconnect = self.disconnect_trials * (self.pause_s * 3 + 2) + min(held, self.admission_wait_s)
        return len(MODES) * reply_s + cells + pauses + disconnect

    def describe(self) -> str:
        return (
            f"{len(MODES)} modes x levels {list(self.levels)} x {self.rounds} rounds of simultaneous requests "
            f"(max_tokens={self.max_tokens}), {len(MODES)} reference requests, {self.disconnect_trials} disconnect "
            f"trials (max_tokens={self.disconnect_tokens}), one admission test of {self.admission_cap} held buffered requests "
            f"(probes for up to {self.admission_wait_s:.0f} s): about {self.request_count()} requests. Estimated "
            f"{self.estimate_s(40) / 60:.0f}-{self.estimate_s(10) / 60:.0f} min at 40-10 tok/s; the run stops at "
            f"{self.deadline_s:.0f} s whatever is left."
        )


@dataclass
class Run:
    target: Target
    plan: Plan
    checkpoint: Any = None  # called with no arguments after every cell and phase
    started: float = field(default_factory=time.monotonic)

    def left(self) -> float:
        return self.plan.deadline_s - (time.monotonic() - self.started)

    def _save(self) -> None:
        if self.checkpoint is not None:
            self.checkpoint()

    def burst(self, n: int, mode: str, max_tokens: int, abort_after: int | None = None) -> list[Result]:
        """``n`` requests released together by a barrier."""
        barrier = threading.Barrier(n)
        out: list[Result | None] = [None] * n

        def one(i: int) -> None:
            barrier.wait()
            out[i] = chat(self.target, mode=mode, max_tokens=max_tokens, abort_after_chunks=abort_after)

        threads = [threading.Thread(target=one, args=(i,), daemon=True) for i in range(n)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(self.target.timeout_s + 30)
        return [r if r is not None else Result(mode=mode, error="thread did not finish") for r in out]

    def load(self, report: dict[str, Any]) -> None:
        """Fill ``report`` (the load section) cell by cell, saving after each; a deadline keeps the partial cell."""
        report.setdefault("reference", {})
        report.setdefault("cells", [])
        for mode in MODES:
            ref = chat(self.target, mode=mode, max_tokens=self.plan.max_tokens)
            ref.klass = classify(ref, None)
            report["reference"][mode] = asdict(ref)
            baseline = ref.tokens() if ref.klass == "complete" else None
            for level in self.plan.levels:
                results: list[Result] = []
                cell: dict[str, Any] = {"mode": mode, "concurrency": level, "baseline_tokens": baseline}
                report["cells"].append(cell)
                cell.update(summarize(results), partial=True, requests=[])
                for _ in range(self.plan.rounds):
                    if self.left() <= 0:
                        report["stopped_at_deadline"] = True
                        self._save()
                        return
                    for r in self.burst(level, mode, self.plan.max_tokens):
                        r.klass = classify(r, baseline)
                        results.append(r)
                    # Saved after every round, so a Ctrl-C keeps the rounds already measured.
                    cell.update(summarize(results), requests=[asdict(r) for r in results])
                    self._save()
                    time.sleep(self.plan.pause_s)
                cell["partial"] = False
                self._save()

    def probe(self) -> Result:
        return chat(self.target, mode="buffered", max_tokens=1)

    def disconnect(self) -> dict[str, Any]:
        idle = [self.probe() for _ in range(3)]
        idle_ok = [r.latency_s for r in idle if r.status == 200 and r.latency_s is not None]
        trials = []
        stopped = False
        for _ in range(self.plan.disconnect_trials):
            if self.left() <= 0:
                stopped = True
                break
            dropped = chat(self.target, mode="streamed", max_tokens=self.plan.disconnect_tokens, abort_after_chunks=1)
            after = self.probe()
            trials.append({"dropped": asdict(dropped), "probe_after": asdict(after)})
            time.sleep(self.plan.pause_s * 3)  # let any orphan finish before the next trial
        admission = self.admission() if self.left() > 0 else None
        return {
            "caveat": "with interrupt_requests on, a probe pre-empts a running generation, so a fast probe does not "
            "prove the orphan stopped; through LeaderProxy the drop comes after the first ~16 KiB relay batch (#1890)",
            "idle_probes": [asdict(r) for r in idle],
            "idle_probe_p50_s": percentile(idle_ok, 50),
            "trials": trials,
            "admission": admission,
            "stopped_at_deadline": stopped or admission is None or bool(admission.get("stopped_at_deadline")),
        }

    def admission(self) -> dict[str, Any]:
        """Fill the cap with BUFFERED requests, check it is full, drop them all, then probe until one is admitted.

        Buffered, because streams pre-empt each other under ``interrupt_requests`` and free their slots before the
        drop (the delta review measured it); a buffered request queues on llama's lock and keeps its proxy slot.
        The proxy notices a dropped client only when it next writes, i.e. when the upstream answers, so
        ``admitted_after_s`` measures how long dropped clients keep holding the cap. A probe's ``sent_s`` is when it
        was sent (when the proxy admits it); its reply may then wait on llama's lock."""
        cap = self.plan.admission_cap
        held: list[tuple[http.client.HTTPConnection, str | None]] = []
        _, _, _, path = self.target.split()
        for _ in range(cap):
            conn = self.target.connection(timeout=30)
            try:
                conn.request(
                    "POST",
                    f"{path}/chat/completions",
                    body=_body(self.target, max_tokens=self.plan.disconnect_tokens, stream=False),
                    headers=self.target.headers(),
                )
                held.append((conn, "sent"))  # the reply is never awaited: the request holds its slot
            except (OSError, http.client.HTTPException) as exc:
                print(f"  admission request not sent: {exc}", file=sys.stderr)
                held.append((conn, None))
        # At once: the proxy admits a request on receipt, and a model that stops early (EOS before max_tokens) can
        # finish the held requests within a second (the dry run's SmolLM did, in ~1 s for all four).
        time.sleep(0.2)
        one_more = self.probe()
        saturated = one_more.status == 429 and one_more.reason_429 == "concurrency"
        # A one-more that never reached admission (connect failure, 401/403) or hit the rate limiter says nothing
        # about the cap: probe_failed, not not_saturated (which means the one-more was admitted).
        one_more_failed = not saturated and (one_more.status == 429 or not probe_admitted(one_more))
        dropped_at = time.monotonic()
        for conn, _ in held:
            _drop(conn)
            conn.close()
        probes = []
        admitted_after = None
        probe_failed = one_more_failed
        while not probe_failed and time.monotonic() - dropped_at < self.plan.admission_wait_s and self.left() > 0:
            sent_s = round(time.monotonic() - dropped_at, 3)
            r = self.probe()
            probes.append(
                {
                    "sent_s": sent_s,
                    "done_s": round(time.monotonic() - dropped_at, 3),
                    "status": r.status,
                    "reason_429": r.reason_429,
                    "error": r.error,
                }
            )
            if probe_admitted(r):
                admitted_after = sent_s
                break
            if r.status != 429 or r.reason_429 != "concurrency":  # refused before admission, never reached the
                probe_failed = True  # proxy, or hit the rate limiter (which says nothing about the cap)
                break
            time.sleep(0.5)
        return {
            "stopped_at_deadline": admitted_after is None and self.left() <= 0,
            "held_requests": [s for _, s in held],
            "one_more": {"status": one_more.status, "reason_429": one_more.reason_429},
            "verdict": "probe_failed" if probe_failed else ("saturated" if saturated else "not_saturated"),
            "admitted_after_s": admitted_after,
            "probes": probes,
            "caveat": "read admitted_after_s only when verdict is saturated; it is the send time of the first probe not "
            "refused with a 429 (at most 0.5 s plus one 429 round trip late); that probe's done_s includes the drain of "
            "the held requests on llama's lock, and a status of None there is a client timeout, still admitted",
        }


# ── target, provenance, refusal ──────────────────────────────────────────────────────────────────────────────────


def is_local_host(host: str) -> bool:
    """Whether ``host`` names this machine: an unspecified or loopback address, or one this machine can bind (every
    interface's address, the Tailscale one included). An unresolvable host counts as local (fail closed)."""
    try:
        infos = socket.getaddrinfo(host, None)
    except OSError:
        return True
    for family, _, _, _, sockaddr in infos:
        addr = ipaddress.ip_address(str(sockaddr[0]).split("%")[0])
        if addr.is_loopback or addr.is_unspecified:
            return True
        try:
            with socket.socket(family, socket.SOCK_DGRAM) as s:
                s.bind((sockaddr[0], 0) if family == socket.AF_INET else sockaddr[:1] + (0,) + tuple(sockaddr[2:]))
                return True
        except OSError:
            continue
    return False


def normalize_base(url: str) -> str:
    """``.../v1`` without a trailing slash, as ``maxim peer connect`` writes it."""
    url = url.rstrip("/")
    return url if url.endswith("/v1") else f"{url}/v1"


def same_origin(a: str, b: str) -> bool:
    pa, pb = urlsplit(a), urlsplit(b)
    return (pa.scheme, pa.hostname, pa.port) == (pb.scheme, pb.hostname, pb.port)


def target_from_config() -> tuple[str, str | None, str | None]:
    """The peer URL, key and model ``maxim peer connect`` wrote (``lanes.large``)."""
    from maxim.runtime.config_loader import load_config, resolve_api_key_ref

    lane = load_config().lanes.large
    return lane.remote_url or "", resolve_api_key_ref(lane.remote_api_key_ref), lane.remote_model


def _get_json(target: Target, route: str) -> dict[str, Any]:
    conn = target.connection(timeout=15)
    try:
        conn.request("GET", route, headers=target.headers())
        resp = conn.getresponse()
        body = resp.read()[:8000]
        try:
            return {"status": resp.status, "body": json.loads(body)}
        except ValueError:
            return {"status": resp.status, "body": body.decode("utf-8", "replace")}
    except (OSError, http.client.HTTPException) as exc:
        return {"error": f"{type(exc).__name__}: {exc}"[:300]}
    finally:
        conn.close()


def code_under_test(target: Target) -> dict[str, Any]:
    """What the target says about itself (self-reported, never verified). Uses
    ``/v1/debug/status`` and ``/v1/debug/version`` (LeaderProxy only, no upstream call) and ``/models``."""
    _, _, _, path = target.split()
    root = path[: -len("/v1")] if path.endswith("/v1") else path
    status = _get_json(target, f"{root}/v1/debug/status")
    version = _get_json(target, f"{root}/v1/debug/version")
    models = _get_json(target, f"{path}/models")
    status_body = status.get("body") if isinstance(status.get("body"), dict) else {}
    version_body = version.get("body") if isinstance(version.get("body"), dict) else {}
    model_ids = (
        [m.get("id") for m in (models.get("body") or {}).get("data", [])]
        if isinstance(models.get("body"), dict)
        else []
    )
    return {
        "source": "self-reported",
        "is_leader_proxy": status.get("status") == 200 and "maxim_uptime_s" in status_body,
        "remote_version": version_body.get("version"),
        "remote_git_hash": version_body.get("git_hash"),
        "llm_model": status_body.get("llm_model"),
        "served_models": model_ids,
        "raw": {"status": status, "version": version, "models": models},
    }


def write_report(path: str, report: dict[str, Any]) -> None:
    from maxim.utils.atomic_io import atomic_write_json
    from maxim.utils.format_version import with_format_version

    atomic_write_json(path, with_format_version(report))


def _parse(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--url", help="the .../v1 base URL (default: lanes.large.remote_url from `maxim peer connect`)")
    p.add_argument("--no-auth", action="store_true", help="send no bearer key (a bare local llama.cpp server)")
    p.add_argument("--model", help="model id to request (default: lanes.large.remote_model, else the server's)")
    p.add_argument("--out", required=True, help="where the JSON report goes (keep it out of the public repo)")
    p.add_argument("--allow-local", action="store_true", help="dry run: permit a target on this machine or not a proxy")
    p.add_argument("--plan", action="store_true", help="print the plan and send nothing")
    p.add_argument("--levels", default=",".join(map(str, CONCURRENCY_LEVELS)))
    p.add_argument("--rounds", type=int, default=Plan.rounds)
    p.add_argument("--max-tokens", type=int, default=Plan.max_tokens)
    p.add_argument("--disconnect-tokens", type=int, default=Plan.disconnect_tokens)
    p.add_argument("--disconnect-trials", type=int, default=Plan.disconnect_trials)
    p.add_argument(
        "--admission-cap",
        type=int,
        default=None,
        help=f"the leader's proxy.max_concurrent (operator-attested; the proxy does not expose it). Unset: the plan "
        f"uses {Plan.admission_cap} and the report says it was not attested",
    )
    p.add_argument("--admission-wait-s", type=float, default=Plan.admission_wait_s)
    p.add_argument("--deadline-s", type=float, default=Plan.deadline_s)
    p.add_argument("--pause-s", type=float, default=Plan.pause_s, help="rest between bursts")
    p.add_argument(
        "--attest-interrupt-requests",
        choices=("default-on", "off", "unknown"),
        default="unknown",
        help="the leader's llama_cpp.server interrupt_requests (#1609); the leader does not expose it",
    )
    p.add_argument("--attest-rate-limit-rpm", default="unknown", help="the leader's proxy.rate_limit_rpm")
    p.add_argument(
        "--attest-no-other-clients",
        action="store_true",
        help="the operator confirms no other client uses the leader during the run (D12/D17)",
    )
    return p.parse_args(argv)


def _plan(args: argparse.Namespace) -> Plan:
    return Plan(
        levels=tuple(int(x) for x in args.levels.split(",") if x.strip()),
        rounds=args.rounds,
        max_tokens=args.max_tokens,
        disconnect_tokens=args.disconnect_tokens,
        disconnect_trials=args.disconnect_trials,
        admission_cap=args.admission_cap if args.admission_cap is not None else Plan.admission_cap,
        admission_wait_s=args.admission_wait_s,
        deadline_s=args.deadline_s,
        pause_s=args.pause_s,
    )


def _resolve_target(args: argparse.Namespace) -> Target | str:
    """The Target, or the refusal to print. The configured key goes only to the configured origin."""
    cfg_url, cfg_key, cfg_model = target_from_config()
    url = normalize_base(args.url or cfg_url) if (args.url or cfg_url) else ""
    if not url:
        return "no target: pass --url or run `maxim peer connect <url>` first"
    key = None
    if not args.no_auth:
        if not cfg_key:
            return "no bearer key resolved from lanes.large.remote_api_key_ref; pass --no-auth for a keyless server"
        if not cfg_url or not same_origin(url, normalize_base(cfg_url)):
            return "--url is not lanes.large.remote_url's origin: the mesh key goes only there (pass --no-auth)"
        key = cfg_key
    return Target(base=url, key=key, model=args.model or cfg_model)


def main(argv: list[str] | None = None) -> int:
    args = _parse(argv)
    plan = _plan(args)
    if args.plan:
        print(plan.describe())
        return 0

    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import _provenance
    import maxim

    try:
        provenance = _provenance.in_process_code_provenance(REPO_ROOT, maxim.__file__, out_path=args.out)
    except _provenance.ProvenanceError as exc:
        print(f"refusing: {exc}", file=sys.stderr)
        return 3

    target = _resolve_target(args)
    if isinstance(target, str):
        print(target, file=sys.stderr)
        return 2
    host = target.split()[1]
    if is_local_host(host) and not args.allow_local:
        print(
            f"refusing: {host} is this machine (or does not resolve). A load harness on the leader measures its "
            "own contention (no-harness-on-leader); run it from another machine, or pass --allow-local for a dry "
            "run.",
            file=sys.stderr,
        )
        return 2
    if not args.allow_local and not args.attest_no_other_clients:
        print(
            "refusing: confirm the leader has no other client for the run (--attest-no-other-clients): another "
            "client's request pre-empts the harness's streams and its numbers stop describing the leader.",
            file=sys.stderr,
        )
        return 2
    attested = {
        "source": "operator-attested",
        "admission_cap": args.admission_cap if args.admission_cap is not None else "not attested",
        "interrupt_requests": args.attest_interrupt_requests,
        "rate_limit_rpm": args.attest_rate_limit_rpm,
        "no_other_clients": args.attest_no_other_clients,
    }
    cut = code_under_test(target)
    if not cut["is_leader_proxy"] and not args.allow_local:
        print(
            f"refusing: /v1/debug/status answered {cut['raw']['status'].get('status', 'nothing')}, so the target is not "
            "a LeaderProxy or the key is wrong (401); its 429 and admission numbers would not describe the leader. "
            "Pass --allow-local for a dry run against a bare server.",
            file=sys.stderr,
        )
        return 2

    print(plan.describe())
    report: dict[str, Any] = {
        "kind": "peer_load_probe",
        "complete": False,
        "harness_provenance": provenance,
        "code_under_test": cut,
        "operator_attested": attested,
        "target": {
            "local": is_local_host(host),
            "authenticated": bool(target.key),
            "model": target.model,
            "run_id": target.run_id,
        },
        "plan": asdict(plan),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "load": {},
        "disconnect": None,
    }
    run = Run(target=target, plan=plan, checkpoint=lambda: write_report(args.out, report))
    try:
        write_report(args.out, report)
        run.load(report["load"])
        report["disconnect"] = run.disconnect() if run.left() > 0 else None
        disc = report["disconnect"]
        report["stopped_at_deadline"] = (
            bool(report["load"].get("stopped_at_deadline")) or disc is None or bool(disc.get("stopped_at_deadline"))
        )
        probe_failed = bool(disc and disc.get("admission") and disc["admission"]["verdict"] == "probe_failed")
        report["complete"] = not report["stopped_at_deadline"] and not probe_failed
    finally:
        report["elapsed_s"] = round(time.monotonic() - run.started, 1)
        write_report(args.out, report)
    print_summary(report)
    print(f"report: {args.out}")
    return 0 if report["complete"] else 4


def summary_caveats(report: dict[str, Any]) -> list[str]:
    """What the printed table cannot show, so a hand copy of it carries its qualifiers."""
    out = []
    if not report.get("complete"):
        out.append("INCOMPLETE: stopped at the deadline, interrupted, or the admission probes failed; * = partial cell")
    cut = report.get("code_under_test") or {}
    if not cut.get("is_leader_proxy"):
        out.append("not a LeaderProxy (dry run): the 429 columns mean nothing")
    attested = report.get("operator_attested") or {}
    if not attested.get("no_other_clients"):
        out.append("no-other-clients NOT attested")
    if attested.get("interrupt_requests") == "unknown":
        out.append("interrupt_requests not attested: read 'intr' with that in mind")
    if attested.get("admission_cap") == "not attested":
        out.append("admission cap not attested (the plan used the default)")
    return out


def print_summary(report: dict[str, Any]) -> None:
    for caveat in summary_caveats(report):
        print(f"CAVEAT: {caveat}")
    print(
        f"{'mode':9} {'c':>2} {'n':>3} {'429%':>5} {'cap429':>6} {'p50 s':>7} {'p95 s':>7} {'ttft50':>7} "
        f"{'compl':>5} {'short':>5} {'intr':>4} {'cut':>4}"
    )
    for cell in report["load"].get("cells", []):
        print(
            f"{cell['mode']:9} {cell['concurrency']:>2}{'*' if cell.get('partial') else ' '}{cell.get('n', 0):>3} "
            f"{(cell.get('rate_429') or 0) * 100:>5.0f} {(cell.get('rate_429_concurrency') or 0) * 100:>6.0f} "
            f"{cell.get('latency_complete_p50_s') or '-':>7} {cell.get('latency_complete_p95_s') or '-':>7} "
            f"{cell.get('ttft_complete_p50_s') or '-':>7} {cell.get('complete', 0):>5} {cell.get('short', 0):>5} "
            f"{cell.get('interrupted', 0):>4} {cell.get('cut', 0):>4}"
        )
    print("(latency and ttft are of complete replies; through LeaderProxy ttft includes its ~16 KiB relay, #1890)")
    disc = report.get("disconnect")
    if disc:
        after = [t["probe_after"]["latency_s"] for t in disc["trials"]]
        print(f"disconnect: idle probe p50 {disc['idle_probe_p50_s']} s; probe right after a drop: {after}")
        adm = disc.get("admission")
        if adm:
            print(
                f"admission: {adm['verdict']} (one-more: {adm['one_more']}); first admitted after "
                f"{adm['admitted_after_s']} s ({len(adm['probes'])} probes)"
            )


if __name__ == "__main__":
    sys.exit(main())
