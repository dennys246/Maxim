#!/usr/bin/env python3
"""Line 6 item 1 (release_1_3_5.md): measure a peer leader's proxy under concurrent load, read-only.

What it measures, against ``<url>/chat/completions`` (an OpenAI-shaped endpoint: the leader's ``LeaderProxy`` on
:8099, or a bare ``llama_cpp.server`` for the dry run):

- **Load:** bursts of 1, 2, 4 and 8 simultaneous requests, buffered and streamed. Per cell: the 429 rate, other
  non-200 statuses, p50/p95 latency (and time to first token when streamed), and truncations.
- **Truncations:** every request asks for the same long, deterministic answer (temperature 0, a fixed seed) capped at
  ``--max-tokens``, so an undisturbed reply runs to the cap. A concurrency-1 reference request per mode gives the
  baseline token count. A reply is ``complete`` when it reaches the baseline with a finish_reason, ``short`` when it
  carries a finish_reason but fewer tokens (the #1609 shape: a concurrent request interrupted it), and ``cut`` when
  the body ended with no finish_reason or the connection broke mid-body.
- **Client disconnect** (does the upstream keep generating?): (a) the idle latency of a 1-token probe; (b) a streamed
  request for ``--disconnect-tokens`` tokens is dropped after its first few chunks and the same probe is sent at once,
  so a probe far slower than idle means the orphan kept the slot; (c) ``--admission-cap`` streams are opened and
  dropped together, then probes poll until one is admitted, so persistent 429s mean the proxy kept counting the
  dropped clients. Caveat: while ``interrupt_requests`` is on (llama-cpp-python's default, #1609), a new request
  pre-empts the running one, so a fast probe in (b) does NOT prove the orphan stopped; (c) and the cell truncations
  still read correctly.

It sends only chat completions and GETs of ``/models`` and the proxy's ``/debug/ping`` and ``/debug/version``: it
changes no leader state. It refuses a target on this machine unless ``--allow-local`` (the dry run), because a load
harness on the leader box measures its own contention (docs/lessons/no-harness-on-leader-machine.md).

The report is one JSON file (``--out``) stamped with the harness's own code provenance
(``_provenance.in_process_code_provenance``: the imported ``maxim`` must be this repo's ``src``) and the target's
self-reported version. It writes nothing under the gated experiment data tree; the numbers go into the release plan
as #1609's baseline by hand.

Usage (the rig window, from the laptop, with ``maxim peer connect`` already done)::

    export PYTHONPATH="$PWD/src"
    python scripts/peer_load_probe.py --out /tmp/peer_load.json

Dry run against a local server (no auth)::

    python scripts/peer_load_probe.py --url http://127.0.0.1:8100/v1 --no-auth --allow-local --out /tmp/dry.json

``--plan`` prints what would be sent and an upper bound on the run time, and sends nothing.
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
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

REPO_ROOT = Path(__file__).resolve().parent.parent
FORMAT_VERSION = "1.0"
CONCURRENCY_LEVELS = (1, 2, 4, 8)
MODES = ("buffered", "streamed")
PROMPT = (
    "Count upward from 1 in English words, one number per line, with no other text. Do not stop until you are told to."
)
SEED = 1609


# ── one request ──────────────────────────────────────────────────────────────────────────────────────────────────


@dataclass
class Target:
    """Where requests go: ``base`` is the ``.../v1`` URL, ``key`` the bearer token (None for a keyless server)."""

    base: str
    key: str | None
    model: str | None = None
    timeout_s: float = 300.0

    def split(self) -> tuple[str, str, int, str]:
        parts = urlsplit(self.base)
        scheme = parts.scheme or "http"
        port = parts.port or (443 if scheme == "https" else 80)
        return scheme, parts.hostname or "", port, parts.path.rstrip("/")

    def headers(self) -> dict[str, str]:
        out = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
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
    status: int | None = None
    latency_s: float | None = None
    ttft_s: float | None = None
    finish_reason: str | None = None
    completion_tokens: int | None = None  # from ``usage`` when the server sends it
    content_chunks: int = 0  # streamed: content-bearing deltas (llama.cpp sends about one per token)
    done_seen: bool = False  # streamed: the ``[DONE]`` sentinel arrived
    aborted: bool = False  # the harness dropped the connection on purpose
    error: str | None = None
    retry_after: str | None = None
    klass: str | None = None  # complete / short / cut, set by classify()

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
    if stream:
        payload["stream_options"] = {"include_usage": True}
    return json.dumps(payload).encode()


def chat(target: Target, *, mode: str, max_tokens: int, abort_after_chunks: int | None = None) -> Result:
    """Send one chat completion and read it to the end, or drop the connection after ``abort_after_chunks``
    content chunks (streamed only). Never raises: a transport failure is the result's ``error``."""
    stream = mode == "streamed"
    result = Result(mode=mode)
    _, _, _, path = target.split()
    conn = target.connection()
    t0 = time.monotonic()
    try:
        conn.request(
            "POST",
            f"{path}/chat/completions",
            body=_body(target, max_tokens=max_tokens, stream=stream),
            headers=target.headers(),
        )
        resp = conn.getresponse()
        result.status = resp.status
        result.retry_after = resp.getheader("Retry-After")
        if resp.status != 200:
            resp.read()
        elif stream:
            _read_stream(resp, result, t0, abort_after_chunks)
        else:
            _read_buffered(resp, result)
    except (OSError, http.client.HTTPException, ValueError) as exc:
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


def _read_stream(resp: http.client.HTTPResponse, result: Result, t0: float, abort_after: int | None) -> None:
    while True:
        raw = resp.readline()
        if not raw:
            return  # the body ended; done_seen tells whether it ended cleanly
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            result.done_seen = True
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
    except OSError as exc:  # the polite close still happens in chat()'s finally
        print(f"  (SO_LINGER not set: {exc})", file=sys.stderr)


# ── classification and summaries ─────────────────────────────────────────────────────────────────────────────────


def classify(result: Result, baseline_tokens: int | None) -> str | None:
    """complete / short / cut for a 200 reply; None for a refused or failed one."""
    if result.status != 200:
        return None
    if result.error or (result.mode == "streamed" and not result.done_seen) or not result.finish_reason:
        return "cut"
    tokens = result.tokens()
    if baseline_tokens is not None and tokens is not None and tokens < baseline_tokens:
        return "short"
    return "complete"


def percentile(values: list[float], q: float) -> float | None:
    """Nearest-rank percentile (q in 0..100); None for no values."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, min(len(ordered), int(-(-q * len(ordered) // 100))))
    return round(ordered[rank - 1], 4)


def summarize(results: list[Result]) -> dict[str, Any]:
    ok = [r for r in results if r.status == 200]
    statuses: dict[str, int] = {}
    for r in results:
        key = str(r.status) if r.status is not None else "transport_error"
        statuses[key] = statuses.get(key, 0) + 1
    finish: dict[str, int] = {}
    for r in ok:
        finish[str(r.finish_reason)] = finish.get(str(r.finish_reason), 0) + 1
    tokens = [t for t in (r.tokens() for r in ok) if t is not None]
    latencies = [r.latency_s for r in ok if r.latency_s is not None]
    ttfts = [r.ttft_s for r in ok if r.ttft_s is not None]
    return {
        "n": len(results),
        "statuses": statuses,
        "rate_429": round(statuses.get("429", 0) / len(results), 4) if results else None,
        "latency_p50_s": percentile(latencies, 50),
        "latency_p95_s": percentile(latencies, 95),
        "ttft_p50_s": percentile(ttfts, 50),
        "ttft_p95_s": percentile(ttfts, 95),
        "complete": sum(r.klass == "complete" for r in ok),
        "short": sum(r.klass == "short" for r in ok),
        "cut": sum(r.klass == "cut" for r in ok),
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
    admission_wait_s: float = 60.0
    deadline_s: float = 1500.0
    pause_s: float = 2.0

    def request_count(self) -> int:
        cells = sum(self.levels) * self.rounds * len(MODES)
        references = len(MODES)
        disconnect = 3 + self.disconnect_trials * 2 + self.admission_cap
        return cells + references + disconnect  # admission probes come on top, bounded by admission_wait_s

    def describe(self) -> str:
        return (
            f"{len(MODES)} modes x levels {list(self.levels)} x {self.rounds} rounds of simultaneous requests "
            f"(max_tokens={self.max_tokens}), {len(MODES)} reference requests, {self.disconnect_trials} disconnect "
            f"trials (max_tokens={self.disconnect_tokens}), one admission test of {self.admission_cap} dropped "
            f"streams (probes for up to {self.admission_wait_s:.0f} s): about {self.request_count()} requests; "
            f"the run stops at {self.deadline_s:.0f} s whatever is left."
        )


@dataclass
class Run:
    target: Target
    plan: Plan
    started: float = field(default_factory=time.monotonic)

    def left(self) -> float:
        return self.plan.deadline_s - (time.monotonic() - self.started)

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

    def load(self) -> dict[str, Any]:
        report: dict[str, Any] = {"reference": {}, "cells": []}
        for mode in MODES:
            ref = chat(self.target, mode=mode, max_tokens=self.plan.max_tokens)
            ref.klass = classify(ref, None)
            report["reference"][mode] = asdict(ref)
            baseline = ref.tokens() if ref.klass == "complete" else None
            for level in self.plan.levels:
                results: list[Result] = []
                for _ in range(self.plan.rounds):
                    if self.left() <= 0:
                        report["stopped_at_deadline"] = True
                        return report
                    for r in self.burst(level, mode, self.plan.max_tokens):
                        r.klass = classify(r, baseline)
                        results.append(r)
                    time.sleep(self.plan.pause_s)
                report["cells"].append(
                    {
                        "mode": mode,
                        "concurrency": level,
                        "baseline_tokens": baseline,
                        **summarize(results),
                        "requests": [asdict(r) for r in results],
                    }
                )
        return report

    def probe(self) -> Result:
        return chat(self.target, mode="buffered", max_tokens=1)

    def disconnect(self) -> dict[str, Any]:
        idle = [self.probe() for _ in range(3)]
        idle_ok = [r.latency_s for r in idle if r.status == 200 and r.latency_s is not None]
        trials = []
        for _ in range(self.plan.disconnect_trials):
            if self.left() <= 0:
                break
            dropped = chat(self.target, mode="streamed", max_tokens=self.plan.disconnect_tokens, abort_after_chunks=3)
            after = self.probe()
            trials.append({"dropped": asdict(dropped), "probe_after": asdict(after)})
            time.sleep(self.plan.pause_s * 3)  # let any orphan finish before the next trial
        return {
            "idle_probes": [asdict(r) for r in idle],
            "idle_probe_p50_s": percentile(idle_ok, 50),
            "trials": trials,
            "admission": self.admission() if self.left() > 0 else None,
        }

    def admission(self) -> dict[str, Any]:
        """Open ``admission_cap`` streams, drop them all after a second, then probe until one is admitted."""
        cap = self.plan.admission_cap
        conns = []
        _, _, _, path = self.target.split()
        for _ in range(cap):
            conn = self.target.connection(timeout=10)
            try:
                conn.request(
                    "POST",
                    f"{path}/chat/completions",
                    body=_body(self.target, max_tokens=self.plan.disconnect_tokens, stream=True),
                    headers=self.target.headers(),
                )
                conns.append(conn)
            except (OSError, http.client.HTTPException) as exc:
                print(f"  admission stream not opened: {exc}", file=sys.stderr)
                conn.close()
        time.sleep(1.0)
        dropped_at = time.monotonic()
        for conn in conns:
            _drop(conn)
            conn.close()
        probes = []
        admitted_after = None
        while time.monotonic() - dropped_at < self.plan.admission_wait_s and self.left() > 0:
            r = self.probe()
            probes.append({"t_s": round(time.monotonic() - dropped_at, 3), "status": r.status, "error": r.error})
            if r.status == 200:
                admitted_after = round(time.monotonic() - dropped_at, 3)
                break
            time.sleep(0.5)
        return {"streams_opened": len(conns), "admitted_after_s": admitted_after, "probes": probes}


# ── target, provenance, refusal ──────────────────────────────────────────────────────────────────────────────────


def is_local_host(host: str) -> bool:
    """Whether ``host`` names this machine (loopback, or an address one of its interfaces holds)."""
    try:
        infos = socket.getaddrinfo(host, None)
    except OSError:
        return False
    addresses = {info[4][0] for info in infos}
    if any(ipaddress.ip_address(a.split("%")[0]).is_loopback for a in addresses):
        return True
    try:
        own = {info[4][0] for info in socket.getaddrinfo(socket.gethostname(), None)}
    except OSError:
        own = set()
    return bool(addresses & own)


def target_from_config() -> tuple[str, str | None, str | None]:
    """The peer URL, key and model ``maxim peer connect`` wrote (``lanes.large``)."""
    from maxim.runtime.config_loader import load_config, resolve_api_key_ref

    lane = load_config().lanes.large
    return lane.remote_url or "", resolve_api_key_ref(lane.remote_api_key_ref), lane.remote_model


def remote_stamp(target: Target) -> dict[str, Any]:
    """What the target says it is. A bare llama.cpp server answers only /models; that is recorded, not fatal."""
    _, _, _, path = target.split()
    root = path[: -len("/v1")] if path.endswith("/v1") else path
    stamp: dict[str, Any] = {}
    for name, route in (
        ("models", f"{path}/models"),
        ("ping", f"{root}/v1/debug/ping"),
        ("version", f"{root}/v1/debug/version"),
    ):
        conn = target.connection(timeout=15)
        try:
            conn.request("GET", route, headers=target.headers())
            resp = conn.getresponse()
            body = resp.read()[:4000]
            try:
                stamp[name] = {"status": resp.status, "body": json.loads(body)}
            except ValueError:
                stamp[name] = {"status": resp.status, "body": body.decode("utf-8", "replace")}
        except (OSError, http.client.HTTPException) as exc:
            stamp[name] = {"error": f"{type(exc).__name__}: {exc}"[:300]}
        finally:
            conn.close()
    return stamp


def _parse(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--url", help="the .../v1 base URL (default: lanes.large.remote_url from `maxim peer connect`)")
    p.add_argument("--no-auth", action="store_true", help="send no bearer key (a bare local llama.cpp server)")
    p.add_argument("--model", help="model id to request (default: lanes.large.remote_model, else the server's)")
    p.add_argument("--out", required=True, help="where the JSON report goes")
    p.add_argument("--allow-local", action="store_true", help="permit a target on this machine (dry run only)")
    p.add_argument("--plan", action="store_true", help="print the plan and send nothing")
    p.add_argument("--levels", default=",".join(map(str, CONCURRENCY_LEVELS)))
    p.add_argument("--rounds", type=int, default=Plan.rounds)
    p.add_argument("--max-tokens", type=int, default=Plan.max_tokens)
    p.add_argument("--disconnect-tokens", type=int, default=Plan.disconnect_tokens)
    p.add_argument("--admission-cap", type=int, default=Plan.admission_cap, help="the proxy's proxy.max_concurrent")
    p.add_argument("--deadline-s", type=float, default=Plan.deadline_s)
    p.add_argument("--disconnect-trials", type=int, default=Plan.disconnect_trials)
    p.add_argument("--pause-s", type=float, default=Plan.pause_s, help="rest between bursts")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse(argv)
    plan = Plan(
        levels=tuple(int(x) for x in args.levels.split(",") if x.strip()),
        rounds=args.rounds,
        max_tokens=args.max_tokens,
        disconnect_tokens=args.disconnect_tokens,
        admission_cap=args.admission_cap,
        deadline_s=args.deadline_s,
        disconnect_trials=args.disconnect_trials,
        pause_s=args.pause_s,
    )
    if args.plan:
        print(plan.describe())
        return 0

    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import _provenance
    import maxim

    provenance = _provenance.in_process_code_provenance(REPO_ROOT, maxim.__file__, out_path=args.out)

    cfg_url, cfg_key, cfg_model = target_from_config()
    url = args.url or cfg_url
    key = None if args.no_auth else cfg_key
    model = args.model or cfg_model
    if not url:
        print("no target: pass --url or run `maxim peer connect <url>` first", file=sys.stderr)
        return 2
    if not args.no_auth and not key:
        print(
            "no bearer key resolved from lanes.large.remote_api_key_ref; pass --no-auth for a keyless server",
            file=sys.stderr,
        )
        return 2
    target = Target(base=url.rstrip("/"), key=key, model=model)
    host = target.split()[1]
    if is_local_host(host) and not args.allow_local:
        print(
            f"refusing: {host} is this machine. A load harness on the leader measures its own contention "
            "(no-harness-on-leader); run it from another machine, or pass --allow-local for a dry run.",
            file=sys.stderr,
        )
        return 2

    print(plan.describe())
    run = Run(target=target, plan=plan)
    report: dict[str, Any] = {
        "_format_version": FORMAT_VERSION,
        "kind": "peer_load_probe",
        "provenance": provenance,
        "target": {"local": is_local_host(host), "authenticated": bool(key), "model": model},
        "remote": remote_stamp(target),
        "plan": asdict(plan),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    report["load"] = run.load()
    report["disconnect"] = run.disconnect() if run.left() > 0 else None
    report["elapsed_s"] = round(time.monotonic() - run.started, 1)
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    print_summary(report)
    print(f"report: {args.out}")
    return 0


def print_summary(report: dict[str, Any]) -> None:
    print(
        f"{'mode':9} {'c':>2} {'n':>3} {'429%':>5} {'p50 s':>7} {'p95 s':>7} {'ttft50':>7} "
        f"{'compl':>5} {'short':>5} {'cut':>4}"
    )
    for cell in report["load"]["cells"]:
        rate = cell["rate_429"]
        print(
            f"{cell['mode']:9} {cell['concurrency']:>2} {cell['n']:>3} "
            f"{(rate or 0) * 100:>5.0f} {cell['latency_p50_s'] or '-':>7} {cell['latency_p95_s'] or '-':>7} "
            f"{cell['ttft_p50_s'] or '-':>7} {cell['complete']:>5} {cell['short']:>5} {cell['cut']:>4}"
        )
    disc = report.get("disconnect")
    if disc:
        after = [t["probe_after"]["latency_s"] for t in disc["trials"]]
        print(f"disconnect: idle probe p50 {disc['idle_probe_p50_s']} s; probe right after a drop: {after}")
        adm = disc.get("admission")
        if adm:
            print(
                f"admission: {adm['streams_opened']} streams dropped; first admitted after "
                f"{adm['admitted_after_s']} s ({len(adm['probes'])} probes)"
            )


if __name__ == "__main__":
    sys.exit(main())
