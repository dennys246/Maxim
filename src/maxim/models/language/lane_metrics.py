"""Per-lane performance counters with reservoir-sampled latency (Phase 8).

Thread-safe metrics for each LLM tier (large/medium/small). Feeds:
  - ``maxim doctor`` — per-lane p50/p99/counts
  - LeaderProxy admission control (Phase 7b) — queue depth, failure rate
  - InferenceRouter health checks (Phase 7d) — latency + failure signals
  - ``MAXIM_LANE_TRACE=1`` — per-request trace enrichment

Design: no external deps, thread-safe via threading.Lock, O(1) record_call.
Latency percentiles use a fixed-size reservoir (last 200 samples) — good
enough for operational decisions without unbounded memory growth.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Any


@dataclass
class LaneMetrics:
    """Per-lane performance counters with reservoir-sampled latency."""

    lane_name: str = ""

    # Monotonic counters
    jobs_submitted: int = 0
    jobs_completed: int = 0
    jobs_failed: int = 0
    failover_count: int = 0

    # Backend attribution
    local_calls: int = 0
    remote_calls: int = 0
    peer_calls: int = 0
    cloud_calls: int = 0

    # Queue pressure
    current_in_flight: int = 0
    peak_in_flight: int = 0

    # Token + cost accumulators
    calls_without_usage: int = 0  # #1265: a session's dispatches whose backend reported no usage
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_cost_usd: float = 0.0

    # Latency reservoir (last 200 samples)
    _latencies: deque[float] = field(
        default_factory=lambda: deque(maxlen=200),
        repr=False,
    )
    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False)

    # Timestamp tracking
    _first_call_time: float = 0.0
    _last_call_time: float = 0.0

    def record_start(self) -> float:
        """Record a job starting. Returns a start timestamp for record_end."""
        with self._lock:
            self.jobs_submitted += 1
            self.current_in_flight += 1
            if self.current_in_flight > self.peak_in_flight:
                self.peak_in_flight = self.current_in_flight
        return time.time()

    def record_end(
        self,
        start_time: float,
        *,
        success: bool = True,
        kind: str = "local",
        input_tokens: int = 0,
        output_tokens: int = 0,
        cost_usd: float = 0.0,
        failover: bool = False,
    ) -> float:
        """Record a completed job. Returns the latency in ms."""
        latency_ms = (time.time() - start_time) * 1000
        now = time.time()

        with self._lock:
            self.current_in_flight = max(0, self.current_in_flight - 1)
            self._latencies.append(latency_ms)
            self._last_call_time = now
            if self._first_call_time == 0.0:
                self._first_call_time = now

            if success:
                self.jobs_completed += 1
            else:
                self.jobs_failed += 1

            if failover:
                self.failover_count += 1

            # Attribution
            if kind == "local":
                self.local_calls += 1
            elif kind == "remote" or kind == "self-hosted":
                self.remote_calls += 1
            elif kind == "peer":
                self.peer_calls += 1
            elif kind == "cloud":
                self.cloud_calls += 1

            self.total_input_tokens += input_tokens
            self.total_output_tokens += output_tokens
            self.total_cost_usd += cost_usd

        return latency_ms

    def add_tokens(self, *, input_tokens: int = 0, output_tokens: int = 0) -> None:
        """Add token counts to a job already ended with :meth:`record_end` (the LeaderProxy ends a forward in its
        ``finally``, then parses the body for usage, #1609)."""
        with self._lock:
            self.total_input_tokens += input_tokens
            self.total_output_tokens += output_tokens

    def record_call(
        self,
        latency_ms: float,
        *,
        success: bool = True,
        kind: str = "local",
        input_tokens: int = 0,
        output_tokens: int = 0,
        cost_usd: float = 0.0,
        usage_missing: bool = False,
    ) -> None:
        """Record a call with a known latency (e.g. from the LeaderProxy). ``usage_missing``: its backend reported no
        token usage (counted in ``calls_without_usage``, #1265).

        Use record_start/record_end for calls where you control both ends.
        Use this for externally-timed calls (proxy logs, etc.).
        """
        now = time.time()
        with self._lock:
            self.jobs_submitted += 1
            self._latencies.append(latency_ms)
            self._last_call_time = now
            if self._first_call_time == 0.0:
                self._first_call_time = now

            if success:
                self.jobs_completed += 1
            else:
                self.jobs_failed += 1

            if kind == "local":
                self.local_calls += 1
            elif kind == "remote" or kind == "self-hosted":
                self.remote_calls += 1
            elif kind == "peer":
                self.peer_calls += 1
            elif kind == "cloud":
                self.cloud_calls += 1

            self.total_input_tokens += input_tokens
            self.total_output_tokens += output_tokens
            self.total_cost_usd += cost_usd
            if usage_missing:
                self.calls_without_usage += 1

    # ─── derived properties ───────────────────────────────────────────

    @property
    def avg_latency_ms(self) -> float:
        with self._lock:
            if not self._latencies:
                return 0.0
            return sum(self._latencies) / len(self._latencies)

    @property
    def p50_latency_ms(self) -> float:
        return self._percentile(50)

    @property
    def p99_latency_ms(self) -> float:
        return self._percentile(99)

    @property
    def failure_rate(self) -> float:
        with self._lock:
            total = self.jobs_completed + self.jobs_failed
            if total == 0:
                return 0.0
            return self.jobs_failed / total

    @property
    def remote_ratio(self) -> float:
        with self._lock:
            total = self.local_calls + self.remote_calls + self.peer_calls + self.cloud_calls
            if total == 0:
                return 0.0
            return (self.remote_calls + self.peer_calls + self.cloud_calls) / total

    @property
    def total_tokens(self) -> int:
        with self._lock:
            return self.total_input_tokens + self.total_output_tokens

    @property
    def uptime_s(self) -> float:
        with self._lock:
            if self._first_call_time == 0.0:
                return 0.0
            return time.time() - self._first_call_time

    def _percentile(self, pct: int) -> float:
        with self._lock:
            return _percentile_of(self._latencies, pct)

    # ─── snapshot / serialization ─────────────────────────────────────

    def snapshot(self) -> dict[str, Any]:
        """Thread-safe snapshot of all metrics for logging / doctor / API."""
        with self._lock:
            return {
                "lane": self.lane_name,
                "jobs_submitted": self.jobs_submitted,
                "jobs_completed": self.jobs_completed,
                "jobs_failed": self.jobs_failed,
                "failover_count": self.failover_count,
                "failure_rate": round(self.failure_rate, 3),
                "in_flight": self.current_in_flight,
                "peak_in_flight": self.peak_in_flight,
                "avg_latency_ms": round(self.avg_latency_ms, 1),
                "p50_latency_ms": round(self.p50_latency_ms, 1),
                "p99_latency_ms": round(self.p99_latency_ms, 1),
                "local_calls": self.local_calls,
                "remote_calls": self.remote_calls,
                "peer_calls": self.peer_calls,
                "cloud_calls": self.cloud_calls,
                "total_input_tokens": self.total_input_tokens,
                "total_output_tokens": self.total_output_tokens,
                "total_cost_usd": round(self.total_cost_usd, 4),
            }

    def latencies(self) -> list[float]:
        """A copy of the latency reservoir (the most recent 200 samples)."""
        with self._lock:
            return list(self._latencies)

    def format_compact(self) -> str:
        """One-line summary for doctor / banner output."""
        parts = [self.lane_name or "?"]
        with self._lock:
            total = self.jobs_completed + self.jobs_failed
            if total == 0:
                parts.append("no calls yet")
            else:
                parts.append(f"{total} calls")
                parts.append(f"p50={self.p50_latency_ms:.0f}ms")
                parts.append(f"p99={self.p99_latency_ms:.0f}ms")
                if self.jobs_failed > 0:
                    parts.append(f"fail={self.failure_rate:.0%}")
                parts.append(f"tokens={self.total_input_tokens}in+{self.total_output_tokens}out")
                if self.total_cost_usd > 0:
                    parts.append(f"${self.total_cost_usd:.4f}")
        return " | ".join(parts)


class MetricsRegistry:
    """Central registry of per-lane LaneMetrics instances.

    One instance per process, shared between LaneBackendManager and
    LeaderProxy. Thread-safe creation of per-lane metrics on first access.
    """

    def __init__(self) -> None:
        self._metrics: dict[str, LaneMetrics] = {}
        self._lock = threading.Lock()

    def get(self, lane_name: str) -> LaneMetrics:
        """Get or create metrics for a lane. Thread-safe."""
        with self._lock:
            if lane_name not in self._metrics:
                self._metrics[lane_name] = LaneMetrics(lane_name=lane_name)
            return self._metrics[lane_name]

    def all_metrics(self) -> dict[str, LaneMetrics]:
        """Snapshot of all lane metrics."""
        with self._lock:
            return dict(self._metrics)

    def snapshot(self) -> dict[str, dict[str, Any]]:
        """Full snapshot for doctor / API."""
        with self._lock:
            return {name: m.snapshot() for name, m in self._metrics.items()}


def _percentile_of(samples: Any, pct: int) -> float:
    """The ``pct`` percentile of ``samples`` (nearest rank, as the lanes have always reported it); 0.0 if empty."""
    if not samples:
        return 0.0
    ordered = sorted(samples)
    idx = max(0, min(len(ordered) - 1, int(len(ordered) * pct / 100)))
    return ordered[idx]


# Module-level singleton — shared between lane manager + proxy
_global_registry: MetricsRegistry | None = None
_registry_lock = threading.Lock()


def get_metrics_registry() -> MetricsRegistry:
    """Get the global MetricsRegistry singleton."""
    global _global_registry
    with _registry_lock:
        if _global_registry is None:
            _global_registry = MetricsRegistry()
        return _global_registry


# ─── Plan 3 R2.5: typed-exception safety-net counter ────────────────────
#
# Incremented whenever :meth:`LLMRouter._try_provider` hits its
# ``except Exception`` safety-net branch — meaning a backend raised
# something outside the :class:`BackendError` hierarchy. Non-zero means
# the typed taxonomy has a gap; file a bug and either extend the
# hierarchy or wrap the call site. The router has explicit ordering of
# ``except BackendOverloaded / BackendAuthFailed / BackendModelMissing /
# BackendInferenceBroken / BackendTimeout / BackendDown / BackendContextOverflow /
# BackendError``
# before the safety net, so this counter should stay at zero under
# normal operation.
_backend_unclassified_errors: dict[str, int] = {}
_backend_unclassified_lock = threading.Lock()


def record_backend_unclassified_error(provider: str) -> None:
    """Bump the ``backend_unclassified_errors_total{provider}`` counter."""
    with _backend_unclassified_lock:
        _backend_unclassified_errors[provider] = _backend_unclassified_errors.get(provider, 0) + 1


def reset_backend_unclassified_errors() -> None:
    """Test helper — reset the counter between tests."""
    with _backend_unclassified_lock:
        _backend_unclassified_errors.clear()


# ─── #1265: a simulation session's own lane metrics ─────────────────────
#
# The process registry above holds the LeaderProxy's forwards and is read by doctor, the heartbeat and the proxy; a
# sim's own calls never reach it. A sim opens a sink under its ``session_id``; ``LLMRouter._complete_text_locked``
# records each dispatch into the sink of the session it is bound to (its request dict, else the bound request
# context), the report reads the sink (``read_session_sink``, as often as the run saves its report), and the run's
# teardown closes it. A dispatch bound to no open sink counts as unattributed, never dropped.

logger = logging.getLogger(__name__)

# Open sinks are bounded, a backstop: a setup that raises closes its sink through the setup-abort ledger, and the
# oldest is evicted (logged) only past this many.
MAX_OPEN_SESSION_SINKS = 32


@dataclass
class _SessionSink:
    registry: MetricsRegistry
    unattributed_at_open: int
    # Two runs opened the same session id (timestamp ids collide within a second): their calls cannot be told apart.
    collided: bool = False


@dataclass(frozen=True)
class SessionLaneMetrics:
    """What a session sink holds when read: the session's own registry, how many dispatches in the process were
    bound to no open sink while it was open (any router user in the process, not only this run), and whether another
    run opened the same session id (its numbers then mix two runs). In-process only, never persisted or sent: the
    report reads it into ``lane_breakdown`` and its root fields."""

    registry: MetricsRegistry
    unattributed_calls: int
    collided: bool


_session_sinks: OrderedDict[str, _SessionSink] = OrderedDict()
_unattributed_calls = 0
_record_failure_logged = False
_sinks_lock = threading.Lock()


def open_session_sink(session_id: str) -> None:
    """Start collecting ``session_id``'s dispatches (a sim's start). An id that is already open is kept and marked
    collided, never reset: a second run under the same id must not erase the first's calls."""
    with _sinks_lock:
        existing = _session_sinks.get(session_id)
        if existing is not None:
            existing.collided = True
            logger.warning("lane metrics: session %s opened twice; its lane metrics mix two runs", session_id)
            return
        while len(_session_sinks) >= MAX_OPEN_SESSION_SINKS:
            evicted, _ = _session_sinks.popitem(last=False)
            logger.warning("lane metrics: session sink %s evicted unread (too many open sessions)", evicted)
        _session_sinks[session_id] = _SessionSink(MetricsRegistry(), _unattributed_calls)


def read_session_sink(session_id: str | None) -> SessionLaneMetrics | None:
    """What ``session_id``'s sink holds now, leaving it open (a stopped run saves its report twice); ``None`` if no
    such sink is open."""
    if session_id is None:
        return None
    with _sinks_lock:
        sink = _session_sinks.get(session_id)
        if sink is None:
            return None
        return SessionLaneMetrics(sink.registry, _unattributed_calls - sink.unattributed_at_open, sink.collided)


def close_session_sink(session_id: str | None) -> None:
    """Stop collecting ``session_id``'s dispatches (the run's teardown, or its setup's abort). A no-op if not open."""
    if session_id is None:
        return
    with _sinks_lock:
        _session_sinks.pop(session_id, None)


def _as_int(value: Any) -> int:
    try:
        return max(0, int(value))
    except (TypeError, ValueError, OverflowError):
        return 0


def _as_float(value: Any) -> float:
    try:
        f = float(value)
    except (TypeError, ValueError, OverflowError):
        return 0.0
    return f if f == f and f not in (float("inf"), float("-inf")) else 0.0


def record_session_call(session_id: Any, lane: Any, *, latency_ms: float, success: bool, kind: Any, usage: Any) -> None:
    """One router dispatch, into the sink of the session it is bound to, or the process's unattributed count.

    ``kind`` is the call kind, or a callable returning it (resolved here, inside the guard). Never raises (it runs in
    the router's ``finally``): a bad value is coerced (a non-string lane reads ``"unknown"``, non-numeric usage reads
    0), and an unexpected failure is logged once per process.
    """
    global _unattributed_calls, _record_failure_logged
    try:
        lane_name = lane if isinstance(lane, str) and lane else "unknown"
        u = usage if isinstance(usage, dict) else {}
        call_kind = kind() if callable(kind) else kind
        with _sinks_lock:
            sink = _session_sinks.get(session_id) if isinstance(session_id, str) else None
            if sink is None:
                _unattributed_calls += 1
                return
            # Recorded under the sinks lock, so a close never races a write it would then lose.
            sink.registry.get(lane_name).record_call(
                _as_float(latency_ms),
                success=bool(success),
                kind=call_kind if isinstance(call_kind, str) else "none",
                input_tokens=_as_int(u.get("input_tokens")),
                output_tokens=_as_int(u.get("output_tokens")),
                cost_usd=_as_float(u.get("cost_usd")),
                usage_missing="input_tokens" not in u and "output_tokens" not in u,
            )
    except Exception:  # never fail the dispatch it measures
        if not _record_failure_logged:
            _record_failure_logged = True
            logger.warning("lane metrics: a session dispatch could not be recorded", exc_info=True)


def metrics_snapshot() -> dict[str, Any]:
    """Combined lane + backend-safety-net metrics snapshot.

    Used by Plan 3's smoke-test invariant:
    ``assert metrics_snapshot()['backend_unclassified_errors_total']['count'] == 0``.
    """
    with _backend_unclassified_lock:
        unclassified = dict(_backend_unclassified_errors)
    total = sum(unclassified.values())
    return {
        "lanes": get_metrics_registry().snapshot(),
        "backend_unclassified_errors_total": {
            "count": total,
            "by_provider": unclassified,
        },
    }


__all__ = [
    "LaneMetrics",
    "MetricsRegistry",
    "SessionLaneMetrics",
    "close_session_sink",
    "get_metrics_registry",
    "metrics_snapshot",
    "open_session_sink",
    "read_session_sink",
    "record_session_call",
    "record_backend_unclassified_error",
    "reset_backend_unclassified_errors",
]
