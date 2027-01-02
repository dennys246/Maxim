"""LLM server state — model persistence, server tracking, health checks.

Extracted from lane_backends.py for single-responsibility decomposition.
Manages the global state for the auto-spawned LLM server process and
provides model persistence + health check utilities.
"""

from __future__ import annotations

import contextlib
import logging
import os
import threading
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

logger = logging.getLogger(__name__)


# ─── Active server tracking (for hot-swap) ────────────────────────────────
_active_spawner: Any | None = None
_active_model: str | None = None
_llm_start_time: float | None = None
_swap_lock = threading.Lock()
# (spawner, BackgroundDigest of its model file, started at spawn), set when the spawner becomes active (baseline floors
# B0): a report reads the model's identity from here, so a server spawned during a sim is hashed from its spawn. The
# third field is B0b's ONE definition of late (docs/plans/baseline_floors_b0b_approach.md §3 ``local_file`` (iii)):
# True only when ``set_active_spawner`` started the digest; a digest :func:`active_spawner_digest` starts later (the
# server ran unhashed until then) is False, and its entries stamp ``local_file_late``.
_spawn_digest: tuple[Any, Any, bool] | None = None
# Set once this process starts a sim (simulation/serving_provenance.py): only then are model files hashed at
# spawn, so a leader that never writes a sim report never reads its GGUF twice.
_digests_requested = False


def request_spawn_digests() -> None:
    """Hash owned servers' model files from their spawn from now on (and the running one now, late), and in-process
    llama model files from their load (``call_accounting.request_load_digests``): only a process that runs sims reads
    its model files a second time."""
    global _digests_requested  # noqa: PLW0603
    from maxim.models.language import call_accounting

    _digests_requested = True
    call_accounting.request_load_digests()
    active_spawner_digest()


def set_active_spawner(spawner: Any | None) -> None:
    """Make ``spawner`` the process's owned server; in a process that runs sims, start hashing its model file in
    the background (not late only when it reads the file the process was launched on)."""
    global _active_spawner, _spawn_digest  # noqa: PLW0603
    from maxim.utils.file_digest import BackgroundDigest

    _active_spawner = spawner
    path = getattr(spawner, "model_path", None)
    if _digests_requested and isinstance(path, str) and path:
        digest = BackgroundDigest(path)
        # Hashed from spawn only if the digest reads the file the process was launched on: the spawner's pre-launch
        # stat (taken before Popen, ``LocalServerSpawner.start``). A swap during startup, or a spawner that took no
        # stat, makes the digest late (B0b fold, executor SF-1).
        prelaunch = getattr(spawner, "prelaunch_stat", None)
        _spawn_digest = (spawner, digest, prelaunch is not None and digest.stat == prelaunch)
    else:
        _spawn_digest = None


def active_spawner() -> Any | None:
    """The process's owned server when it is running, else ``None``."""
    spawner = _active_spawner
    return spawner if spawner is not None and spawner.is_running else None


def active_spawner_digest() -> Any | None:
    """The running owned server's model-file digest, started at its spawn; a server made active without
    :func:`set_active_spawner`, or before this process asked for digests, gets one started now (late). ``None``
    when no owned server runs."""
    info = active_spawner_digest_info()
    return info[0] if info is not None else None


def active_spawner_digest_info() -> tuple[Any, bool] | None:
    """``(digest, started_at_spawn)`` for the running owned server (B0b): ``started_at_spawn`` False when the digest
    began after the server was already serving. ``None`` when no owned server runs or it has no model path."""
    global _spawn_digest  # noqa: PLW0603
    from maxim.utils.file_digest import BackgroundDigest

    spawner = active_spawner()
    if spawner is None:
        return None
    if _spawn_digest is None or _spawn_digest[0] is not spawner:
        path = getattr(spawner, "model_path", None)
        if not (isinstance(path, str) and path):
            return None
        _spawn_digest = (spawner, BackgroundDigest(path), False)
    return _spawn_digest[1], _spawn_digest[2]


_LAZY_MIGRATION_DONE = False


def _model_state_file() -> Path:
    """Return the path to the persisted active model file.

    Plan 2 R2a split the file per role: ``active_llm_model.{role}.txt``.
    Reads ``MAXIM_ROLE`` from env (exported by ``runtime/role.py::detect_and_apply_role``
    at CLI startup). When the env var is missing (a Python-API session),
    asks ``role.resolved_role`` -- the same answer the CLI would have
    exported -- rather than assuming ``leader``.

    Fix #7 (R2 review): runs the legacy-file migration lazily on first
    access per process, so Python-API users (``import maxim``) who never
    go through ``cli.py::main`` also get their ``active_llm_model.txt``
    migrated instead of orphaned. The migration is idempotent and
    gated by a module-level flag so the cost is one ``is_file()`` check
    after the first call.
    """
    from maxim.utils.paths import resolve_user_state

    global _LAZY_MIGRATION_DONE  # noqa: PLW0603
    role = os.environ.get("MAXIM_ROLE", "").strip().lower()
    if not role:
        from maxim.runtime.role import resolved_role

        role = resolved_role()[0]
    if role not in ("leader", "peer", "solo"):
        role = "leader"
    if not _LAZY_MIGRATION_DONE:
        _LAZY_MIGRATION_DONE = True
        try:
            from maxim.runtime.role import migrate_persisted_model_file

            migrate_persisted_model_file(role)  # type: ignore[arg-type]
        except Exception as e:
            logger.warning("lazy persisted-model migration failed: %s", e)
    return resolve_user_state(f"util/active_llm_model.{role}.txt")


def stop_active_spawner() -> None:
    """Stop the global auto-spawned server, releasing VRAM.

    Called during Maxim shutdown so the server doesn't linger until
    the atexit handler fires (which may never run if shutdown hangs).
    """
    global _active_spawner, _active_model, _llm_start_time, _spawn_digest  # noqa: PLW0603
    with _swap_lock:
        spawner = _active_spawner
        _active_spawner = None
        _spawn_digest = None
        _active_model = None
        _llm_start_time = None
    if spawner is not None:
        try:
            spawner.stop()
        except Exception:
            pass


# Weak references to active LLMRouter instances so swap_llm_server can
# update cached n_ctx without importing the router at module level.
_active_routers: list[weakref.ref] = []
_active_routers_lock = threading.Lock()


def register_router(router: Any) -> None:
    """Register an LLMRouter for n_ctx updates on hot-swap."""
    with _active_routers_lock:
        _active_routers.append(weakref.ref(router))


def _find_active_routers() -> list[Any]:
    """Return all still-alive routers, pruning dead refs."""
    global _active_routers  # noqa: PLW0603
    with _active_routers_lock:
        alive = []
        for ref in _active_routers:
            r = ref()
            if r is not None:
                alive.append(r)
        _active_routers = [weakref.ref(r) for r in alive]
    return alive


def read_persisted_model() -> str | None:
    """Read the last swapped model name from disk (survives restarts)."""
    try:
        text = _model_state_file().read_text().strip()
        return text if text else None
    except Exception:
        return None


def write_persisted_model(profile: str | None) -> None:
    """Persist the active model name so auto-spawn uses it after restart."""
    try:
        sf = _model_state_file()
        sf.parent.mkdir(parents=True, exist_ok=True)
        # Atomic write: tmp file + os.replace to avoid partial reads
        import tempfile

        content = (profile or "").encode("utf-8")
        fd, tmp = tempfile.mkstemp(dir=str(sf.parent), suffix=".tmp")
        closed = False
        try:
            os.write(fd, content)
            os.fsync(fd)
            os.close(fd)
            closed = True
            os.replace(tmp, str(sf))
        except BaseException:
            if not closed:
                os.close(fd)
            with contextlib.suppress(OSError):
                os.unlink(tmp)
            raise
    except Exception as e:
        logger.warning("Failed to persist model state: %s", e)


# ─── Structured probe (peer_leader_flexibility_plan P6) ──────────────────────


ProbeOutcome = Literal[
    "ok",
    "auth_rejected",
    "dns_fail",
    "connection_refused",
    "tls_error",
    "timeout",
    "http_5xx",
    "other",
    "inference_broken",
    # #1609: stage 2 was not sent because the leader proxy reported requests in flight; the leader keeps its lane.
    "busy",
    # #1609: the leader proxy reported its LLM server not ready (``llm_ready`` false); never ``ok``.
    "loading",
]

# #1609: the ``type`` of the leader proxy's 503 for a ``/v1/models`` it has not read yet (its upstream is up but the
# generation lock is held and no list was ever cached). A peer's stage 1 classifies it as ``loading`` (``busy`` when
# the ping shows progressing in-flight work), never ``http_5xx``.
MODELS_UNREAD_TYPE: Final = "models_unread"

# D1: the ``type`` of the leader proxy's 503 when its config.json does not load. Not an outage: a peer reports the
# leader-side fix (run ``maxim doctor`` on the leader) instead of "not responding".
CONFIG_JSON_UNLOADABLE_TYPE: Final = "config_json_unloadable"


@dataclass(frozen=True)
class ProbeResult:
    """Outcome of probing a remote OpenAI-compatible LLM endpoint.

    The structured outcome lets callers distinguish between actually
    unreachable servers and auth-gated servers (where the leader is alive
    but rejected our token). Each outcome maps to a different fix-hint
    message.

    ``latency_ms`` is populated only on outcomes where we actually got an
    HTTP response back (``ok``, ``auth_rejected``, ``http_5xx``, ``other``).
    For network-layer failures it's left None.
    """

    url: str
    outcome: ProbeOutcome
    detail: str
    latency_ms: float | None = None

    @property
    def is_reachable(self) -> bool:
        """True iff the leader is alive and listening (auth-gated counts, and so does ``busy``, #1609: it answered
        and is generating). ``loading`` does not: its LLM server is not up."""
        return self.outcome in ("ok", "auth_rejected", "busy")


# ─── Singleton spawn guard (harness-on-leader cascade fix) ───────────────────
#
# Before binding port 8100 for a fresh llama-cpp-server, probe the port. If a
# server is already alive there serving the right model, REUSE it instead of
# spawning a colliding process. This is the structural fix for the
# harness-on-leader cascade documented in CLAUDE.md ("Don't run the benchmark
# harness on the same machine as the leader"): a sub-sim that auto-detects
# leader role on the leader machine must NOT kill + respawn the leader's live
# server (which collides on the port, kills the upstream, 502s the proxy,
# and takes the tunnel down).


# Decision values returned by :func:`check_existing_llm_server` (Final, so each types as its literal).
REUSE_EXISTING: Final = "reuse"
SPAWN_NEW: Final = "spawn"


def _read_served_model_id(url: str, api_key: str | None) -> str | None:
    """Return the model id reported by ``GET <url>/v1/models``, or None.

    Reuses :meth:`_MaximPeerBackend._try_discover_served_model` (the canonical
    ``/v1/models`` reader) rather than re-implementing the parse — the served
    name is the first ``data[].id`` entry. Best-effort: any failure (network,
    parse, auth) returns None so the caller treats the served model as
    unknown rather than fabricating a mismatch.
    """
    try:
        from maxim.models.language.maxim_peer_backend import _MaximPeerBackend

        backend = _MaximPeerBackend.for_url(url, api_key=api_key)
        backend._try_discover_served_model()
        served = backend.served_model
        return served or None
    except Exception:  # noqa: BLE001 — discovery is best-effort
        return None


def _served_model_matches(
    served: str | None,
    expected_model_path: str | None,
    expected_profile: str | None,
) -> bool | None:
    """Compare a served model id against the configured model.

    Returns:
      - ``True``  — served model matches the configured profile / GGUF path.
      - ``False`` — served model is positively a DIFFERENT model.
      - ``None``  — served model is unknown / unparseable (cannot decide).

    llama-cpp-server reports ``data[0].id`` as the value passed to its
    ``--model`` flag (the GGUF path) when no ``--model_alias`` is set, so a
    basename comparison against the resolved GGUF path is robust to the
    harness's per-trial ``models/`` symlink (same file, different absolute
    path). The profile name is also accepted in case a future spawn sets an
    explicit alias.
    """
    if not served:
        return None
    s = str(served).strip()
    if not s:
        return None
    s_base = os.path.basename(s)
    if expected_model_path:
        ep = str(expected_model_path)
        if s == ep or (s_base and s_base == os.path.basename(ep)):
            return True
    if expected_profile:
        epf = str(expected_profile).strip()
        if epf and (s == epf or s_base == epf):
            return True
    # We have something to compare against and it didn't match → wrong model.
    if expected_model_path or expected_profile:
        return False
    return None


def _wrong_model_error(url: str, served: str | None, configured: str) -> RuntimeError:
    """The singleton check's refusal of a server on ``url`` serving another model, with the fix commands. It names
    that server's pid rather than advising a box-wide ``pkill`` (#1344 PR 3a: nothing kills a server maxim did not
    start, and an operator's kill should not either). Naming it runs ``lsof`` and ``ps`` (up to 5 s each): a cost on
    this refusal path only."""
    from urllib.parse import urlsplit

    from maxim.runtime.local_server_spawner import describe_port_listener

    port = urlsplit(url).port or 8100
    listener = describe_port_listener(port)
    # Most common cause when configured and served diverge: the operator
    # ran ``maxim --llm <new>`` to swap the runtime server but did not
    # also update ``config.json::llm.profile``. The two state files are
    # intentionally separate (declarative vs runtime, per
    # config_unification.md C2) but the divergence surfaces here when a
    # sub-sim consults the declarative config. Surface concrete fix
    # commands so the operator does not have to read CLAUDE.md to
    # disambiguate.
    return RuntimeError(
        f"Singleton check: an LLM server is already running on {url} but it is "
        f"serving model {served!r}, not the configured {configured!r}. Refusing "
        f"to silently use the wrong model.\n"
        f"\n"
        f"Most likely cause: ``maxim --llm <model>`` swaps the running server "
        f"but does NOT update ``~/.config/maxim/config.json::llm.profile`` "
        f"(declarative config, intentionally separate per config_unification.md "
        f"C2). The two state files have drifted.\n"
        f"\n"
        f"Resolutions (pick one):\n"
        f"  (a) Adopt the served model as the configured one:\n"
        f"        maxim --list-models   # find the profile name matching the served GGUF\n"
        f"        maxim config set llm.profile <profile-name>\n"
        f"  (b) Stop that server ({listener}), then restart with the configured model:\n"
        f"        maxim --llm {configured}\n"
        f"  (c) Stop that server ({listener}) and let this run spawn fresh.\n"
        f"If it is a leftover maxim server, run `maxim llm reap --port {port}` in a terminal.\n"
        f"\n"
        f"See the CLAUDE.md lesson 'Config.json vs active_llm_model.txt drift "
        f"after maxim --llm <model>'."
    )


def check_existing_llm_server(
    *,
    url: str,
    api_key: str | None,
    expected_model_path: str | None = None,
    expected_profile: str | None = None,
    logger: Any | None = None,
    first_timeout_s: float = 0.8,
    retry_timeout_s: float = 2.0,
) -> Literal["reuse", "spawn"]:
    """Singleton guard: decide whether to reuse an existing LLM server.

    Probes ``url`` (``GET /v1/models``) via the canonical probe entry point
    (:meth:`_MaximPeerBackend.health_check`) with a short timeout, then:

    - **HTTP 200, right model** → return ``"reuse"`` (caller points the lane
      at ``url`` and skips spawn).
    - **HTTP 401 to our key** → raise
      :class:`~maxim.runtime.local_server_spawner.LLMServerKeyRejected`
      (#1314, owner decision 2026-10-20). Every spawned server holds a key,
      and this process sends the one its role spawns with, so a 401 means the
      server is not one we can route to (a role mismatch, a rotated mesh key,
      or a foreign server). Reusing it would 401 every call; killing it would
      bring back the harness-on-leader cascade. Fail loud, naming the causes.
    - **Connection-refused / timeout / unreachable** → return ``"spawn"``
      (no existing server; proceed with spawn as today).
    - **HTTP 200, DIFFERENT served model** → raise :class:`RuntimeError`
      (fail loud rather than silently serving the wrong model).

    The probe is delegated to :meth:`_MaximPeerBackend.health_check` so this
    function does not re-implement the probe surface (Plan 3 R2.6 invariant).
    """
    from maxim.models.language.maxim_peer_backend import _MaximPeerBackend

    backend = _MaximPeerBackend.for_url(url, api_key=api_key, model=expected_profile or "default")
    result = backend.health_check(
        first_timeout_s=first_timeout_s,
        retry_timeout_s=retry_timeout_s,
        enable_stage2=False,
    )

    if result.outcome == "auth_rejected":
        from urllib.parse import urlsplit

        from maxim.runtime.local_server_spawner import LLMServerKeyRejected

        raise LLMServerKeyRejected(urlsplit(url).port or 8100)

    if not result.is_reachable:
        # connection_refused / timeout / dns_fail / http_5xx / other / loading →
        # no server we can reuse. Spawn as today; ``preflight_spawn`` then decides without killing (a busy keyed
        # server is waited for). ``busy`` is reachable and goes on to the served-model check below. With
        # ``enable_stage2=False`` they come only from stage 1's typed ``models_unread`` 503, which only a LeaderProxy
        # sends; this check probes llama's own port, so in practice neither occurs here (#1609).
        if logger is not None:
            logger.debug(
                "Singleton check: no reusable server at %s (probe=%s: %s) — will spawn",
                url,
                result.outcome,
                result.detail,
            )
        return SPAWN_NEW

    # outcome "ok" (or "busy"): listener answered /v1/models without auth rejection.
    # Verify the served model before reusing.
    served = _read_served_model_id(url, api_key)
    match = _served_model_matches(served, expected_model_path, expected_profile)

    if match is False:
        raise _wrong_model_error(url, served, expected_profile or expected_model_path or "<unknown>")

    if logger is not None:
        if match is True:
            logger.info(
                "Singleton check: reusing existing llama-cpp-server at %s (served=%s)",
                url,
                served,
            )
        else:
            # match is None — alive but served model unverifiable. Reuse is
            # still the safe choice (avoids the kill+respawn cascade).
            logger.warning(
                "Singleton check: server at %s is alive but its served model could "
                "not be verified (served=%r) — reusing anyway to avoid kill+respawn",
                url,
                served,
            )
    return REUSE_EXISTING


# ─── Before a spawn: is the port free, or held by a server we must not kill? (#1344 PR 3a) ──────────────────────
BUSY_POLL_S = 0.25
# What the one keyed check may spend past the budget: its retry, the served-model read (4 s) and, on a wrong model,
# naming the listener (lsof + ps, 5 s each). A server answering at the end of the budget is then still read.
BUSY_CHECK_PAD_S = 2 * BUSY_POLL_S + 15.0


def preflight_spawn(
    *,
    url: str,
    port: int,
    api_key: str | None,
    expected_model_path: str | None,
    expected_profile: str | None,
    budget_s: float,
    logger: Any | None = None,
) -> Literal["reuse", "spawn"]:
    """After :func:`check_existing_llm_server` answered "spawn": decide without killing anything (#1344 PR 3a, owner
    decisions 2026-11-03: the box-wide stale-server kill is gone).

    - A process stop is pending: :class:`~maxim.exceptions.StopStillPending`, no model load starts.
    - Our own running server is on ``url``: reuse it on a model match (busy, it failed the short probe), else the
      wrong-model refusal ``check_existing_llm_server`` gives an idle one.
    - A KEYLESS ``/v1/models`` (``local_server_spawner.probe_keyless``): refused connection = the port is free, spawn.
      A 401 = a keyed llama-cpp-server, alive and busy: wait for it, see :func:`_await_busy_server`. Anything else
      (an answer without a key, a 403, a timeout): :class:`~maxim.exceptions.LLMServerPortBusy` naming the pid.
    """
    from maxim.exceptions import LLMServerPortBusy, StopStillPending
    from maxim.runtime.local_server_spawner import describe_port_listener, probe_keyless
    from maxim.utils.cancellation import current_stop

    stop = current_stop()
    if stop is not None:
        raise StopStillPending(stop.reason, refused="the LLM server spawn")
    own = active_spawner()
    if own is not None and own.base_url == url:
        if _served_model_matches(own.model_path, expected_model_path, expected_profile) is False:
            raise _wrong_model_error(url, own.model_path, expected_profile or expected_model_path or "<unknown>")
        if logger is not None:
            logger.info("Singleton check: the server at %s is this process's own (busy): reusing it", url)
        return REUSE_EXISTING
    state = probe_keyless(port)
    if state == "absent":
        return SPAWN_NEW
    if state != "keyed":
        raise LLMServerPortBusy(port, describe_port_listener(port), state)
    return _await_busy_server(
        url=url,
        port=port,
        api_key=api_key,
        expected_model_path=expected_model_path,
        expected_profile=expected_profile,
        budget_s=budget_s,
        logger=logger,
    )


def _await_busy_server(
    *,
    url: str,
    port: int,
    api_key: str | None,
    expected_model_path: str | None,
    expected_profile: str | None,
    budget_s: float,
    logger: Any | None,
) -> Literal["reuse", "spawn"]:
    """A keyed server is alive but busy. ONE keyed check, with the whole spawn budget to answer, on a daemon thread
    (a queued keyed request takes the generation lock in turn, so polling would stack them); the caller waits for it
    and for a process stop. "reuse" routes to it; anything short of an answer is :class:`LLMServerPortBusy`, never a
    spawn beside a live listener. Its own refusals (wrong model, a 401 to our key) propagate."""
    import time as _time

    from maxim.exceptions import LLMServerPortBusy, StopStillPending
    from maxim.runtime.local_server_spawner import describe_port_listener
    from maxim.utils.cancellation import current_stop

    box: list[tuple[str, Any]] = []

    def _check() -> None:
        try:
            box.append(
                (
                    "ok",
                    check_existing_llm_server(
                        url=url,
                        api_key=api_key,
                        expected_model_path=expected_model_path,
                        expected_profile=expected_profile,
                        logger=logger,
                        first_timeout_s=budget_s,
                        retry_timeout_s=BUSY_POLL_S,
                    ),
                )
            )
        except BaseException as e:  # carried to the caller: never to threading.excepthook
            box.append(("err", e))

    if logger is not None:
        logger.info("The server on port %d is busy: waiting up to %ds for it to answer", port, int(budget_s))
    worker = threading.Thread(target=_check, name="maxim.busy-server-check", daemon=True)
    worker.start()
    end = _time.monotonic() + budget_s + BUSY_CHECK_PAD_S
    while worker.is_alive() and _time.monotonic() < end:
        stop = current_stop()
        if stop is not None:
            raise StopStillPending(stop.reason, refused="the LLM server spawn")
        worker.join(BUSY_POLL_S)
    if box and box[0][0] == "err":
        raise box[0][1]
    if box and box[0][1] == REUSE_EXISTING:
        return REUSE_EXISTING
    raise LLMServerPortBusy(port, describe_port_listener(port), f"stayed busy for {int(budget_s)}s")


def profile_has_local_file(profile_name: str) -> bool:
    """Return True iff the profile's GGUF file actually exists on disk.

    Used to filter the capability-driven tier table down to models the user
    has actually downloaded. Returns False on any error — fail-closed.

    Explicitly rejects ``.partial`` paths: ``download_file`` writes to a
    ``{dest}.partial`` tmp file and only ``os.replace()`` to the final
    path after size verification. A resolved ``model_path`` ending in
    ``.partial`` means either (a) the profile is mis-configured to point
    at a tmp file, or (b) we somehow resolved against a stale partial
    from a crashed download. Either way, returning True would let the
    spawner try to load a truncated GGUF, which fails in cryptic ways.
    """
    if not profile_name:
        return False
    try:
        from maxim.models.language.config import (
            list_llm_profiles,
            load_llm_config,
            normalize_llm_profile,
        )

        # Fail-closed on UNKNOWN profiles (2026-08-10): load_llm_config
        # silently falls back to the DEFAULT profile for an unknown name, so
        # without this check an unknown profile "has a local file" whenever
        # the default model happens to be downloaded — the host-dependent
        # false-positive that made test_nonexistent_profile pass in CI (no
        # models) and fail on every dev box. Whether load_llm_config's silent
        # fallback is itself correct is a separate, wider question — this
        # honors THIS function's documented fail-closed contract.
        if normalize_llm_profile(profile_name) not in list_llm_profiles():
            return False

        cfg = load_llm_config(profile_override=profile_name)
        model_path = getattr(cfg, "model_path", "") or ""
        if not model_path:
            return False
        if model_path.endswith(".partial"):
            return False
        return Path(model_path).is_file()
    except Exception:
        return False
