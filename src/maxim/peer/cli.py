"""`maxim peer connect/show/forget` — peer-side config management.

Symmetric to `maxim tunnel setup` on the leader side. One-time setup on
the peer machine, then `maxim` auto-reads the stored URL + key on every
subsequent launch.
"""

from __future__ import annotations

import getpass
import sys
from collections.abc import Sequence

from maxim.exceptions import ConfigurationError
from maxim.peer.config import (
    PeerConfig,
    delete_peer_config,
    peer_config_path,
    read_peer_config,
    truncate_key,
    write_peer_config,
)


def _clear_probe_cache(url: str | None = None) -> None:
    """Drop the P6 remote-probe cache so the next startup re-probes.

    Called from peer commands that change the leader's reachability:
    ``connect`` (new URL), ``forget`` (URL gone), ``restart`` (the leader
    is transiently unavailable during the restart), ``update`` (the
    leader process is replaced), ``llm`` (the leader's model is being
    swapped, server is unreachable for 30-90s).

    Best-effort: silently swallows any error so a probe-cache failure
    can never block a peer command.
    """
    try:
        from maxim.runtime import probe_cache

        if url:
            probe_cache.clear_cache_for_url(url)
        else:
            probe_cache.clear_cache()
    except Exception:
        pass


CONNECT_USAGE = """\
Usage: maxim peer connect <url> [options]

One-time setup: stores a leader URL + API key so subsequent `maxim` runs
route inference through it automatically. Mirrors `maxim tunnel setup` on
the leader side.

Options:
  --key KEY        Bearer token (prompts if omitted)
  --model MODEL    Model name to send (optional; server picks default)
  --skip-test      Don't verify connectivity before saving
  --cloud          Mark the URL public-facing (stored in peer.yml only;
                   it does not enable cloud-provider routing)

Maxim sends its model calls through the large lane, which this command points
at the leader. The medium and small lanes serve no model calls.
"""


def run_peer_connect_subcommand(argv: Sequence[str]) -> int:
    """Dispatch peer config subcommands: connect / show / forget.

    **Plan 4 C2:** Role detection runs at the top of this function
    via :func:`maxim.runtime.role.detect_and_apply_role` so that drain
    / resume verbs (and any other verb that resolves a role-scoped
    ``~/.maxim/util/*.{role}.txt`` path) see the correct
    ``MAXIM_ROLE`` env var.

    **J1 guard (C2 pre-merge review):** ``cli.py::main`` already calls
    ``detect_and_apply_role(raw_argv)`` once before dispatching to the
    peer subcommand. Calling it a second time here would:

    - Re-emit ``role_detected`` with ``role_source=env_var`` instead
      of the original ``default`` / ``peer_yml`` / ``mesh_yml`` —
      confusing log noise for operators.
    - Re-fire ``role_divergence`` WARNING if leader_mode disagrees.
    - Re-run ``migrate_persisted_model_file`` (idempotent but wasted).

    So we guard on ``MAXIM_ROLE`` already being set. If it's present,
    we know the full detection pipeline ran upstream in ``main`` and
    skip the duplicate call. If it's absent (shouldn't happen post-C2
    on the normal entry path, but this is defensive — e.g. a direct
    import of ``run_peer_connect_subcommand`` from a test or script),
    we run the full detection so drain state paths resolve correctly.
    """
    import os as _os

    if not _os.environ.get("MAXIM_ROLE"):
        try:
            from maxim.runtime.role import detect_and_apply_role

            detect_and_apply_role(list(argv))
        except Exception as e:  # pragma: no cover - defensive
            import logging as _logging

            _logging.getLogger(__name__).debug("role detection skipped: %s", e)

    if not argv or argv[0] in ("-h", "--help"):
        _print_peer_usage()
        return 0 if argv else 2
    action = argv[0]
    if action == "connect":
        return _cmd_connect(list(argv[1:]))
    if action == "show":
        return _cmd_show()
    if action == "key":
        return _cmd_key(list(argv[1:]))
    if action == "forget":
        return _cmd_forget()
    if action == "update":
        return _cmd_update(list(argv[1:]))
    if action == "restart":
        return _cmd_restart(list(argv[1:]))
    if action == "llm":
        return _cmd_llm(list(argv[1:]))
    if action == "version":
        return _cmd_version(list(argv[1:]))
    if action == "logs":
        return _cmd_logs(list(argv[1:]))
    if action == "install":
        return _cmd_install(list(argv[1:]))
    if action == "deps":
        return _cmd_deps(list(argv[1:]))
    if action == "list-nodes":
        from maxim.peer.mesh_cli import run_list_nodes

        return run_list_nodes(list(argv[1:]))
    if action == "list-drained":
        from maxim.peer.mesh_cli import run_list_drained

        return run_list_drained(list(argv[1:]))
    if action == "init-mesh":
        from maxim.peer.mesh_setup import run_init_mesh

        return run_init_mesh(list(argv[1:]))
    if action == "add-node":
        from maxim.peer.mesh_setup import run_add_node

        return run_add_node(list(argv[1:]))
    if action == "remove-node":
        from maxim.peer.mesh_setup import run_remove_node

        return run_remove_node(list(argv[1:]))
    if action == "--node":
        from maxim.peer.mesh_cli import run_node_subcommand

        return run_node_subcommand(list(argv))
    # Fall through to maxim.doctor.cli for `peer test` (kept in doctor/ because
    # test is a diagnostic, not a configuration subcommand)
    if action == "test":
        from maxim.doctor.cli import run_peer_subcommand

        return run_peer_subcommand(argv)
    print(f"Unknown peer action: {action}", file=sys.stderr)
    _print_peer_usage()
    return 2


def _print_peer_usage() -> None:
    print("Usage: maxim peer <action> [options]")
    print()
    print("Actions:")
    print("  connect <url>    Configure this peer to route inference to a leader")
    print("  show             Show current peer configuration")
    print("  key              Print the stored API key (for export/scripting)")
    print("  key set <key>    Update the stored API key without re-running connect")
    print("  forget           Remove stored peer config")
    print("  test <url>       Verify a leader URL is reachable + authenticated")
    print("  update [url]     Pull + install on leader (--dry-run, --force)")
    print("  restart [url]    Soft-restart maxim on leader (reloads code)")
    print("  llm <model>     Hot-swap the LLM model on the leader")
    print("  version [url]    Show maxim version on leader (and local)")
    print("  logs [url]       Tail live logs from leader (-f to follow)")
    print("  install <extras> Install optional extras on leader (e.g., semantic,llm-torch)")
    print("  deps [url]       Show installed packages on leader")
    print("  list-nodes       List mesh nodes + live status (Plan 4 C1)")
    print("  list-drained     List currently drained mesh nodes (Plan 4 C2)")
    print("  init-mesh        Synthesize mesh.yml from peer.yml (Plan 4 C3.1)")
    print("  add-node <name>  Add a node to mesh.yml (Plan 4 C3.2)")
    print("                   Required: --url <url>; optional: --role peer|leader, --force")
    print("  remove-node <n>  Remove a node from mesh.yml (Plan 4 C3.2)")
    print("                   Auto-clears drain state for the removed node")
    print("  --node <n> <v>   Per-node verbs: status|health|drain|resume|install|")
    print("                   update|restart|llm")


# ─── connect ──────────────────────────────────────────────────────────────


def _unknown_connect_arg(arg: str) -> str:
    """The message for an argument ``connect`` does not take. It never repeats what was typed: that may be a key."""
    name = arg.partition("=")[0]
    if name in ("--key", "--model"):
        return f"{name} needs a value after a space: {name} VALUE"
    if name in ("--skip-test", "--cloud"):
        return f"{name} takes no value"
    return "Unknown option or extra argument after the URL (see `maxim peer connect --help`)"


def _cmd_connect(argv: list[str]) -> int:
    if not argv or argv[0] in ("-h", "--help"):
        print(CONNECT_USAGE)
        return 0 if argv else 2

    if argv[0].startswith("-"):
        # Not echoed: an option typed before the URL may hold the key.
        print("The leader's URL comes first: maxim peer connect <url> [options]", file=sys.stderr)
        return 2

    url = argv[0].rstrip("/")
    if not url.endswith("/v1"):
        url = url + "/v1"

    # Parse options
    key: str | None = None
    model: str | None = None
    skip_test = False
    i = 1
    while i < len(argv):
        a = argv[i]
        if a == "--key" and i + 1 < len(argv):
            key = argv[i + 1]
            i += 2
        elif a == "--model" and i + 1 < len(argv):
            model = argv[i + 1]
            i += 2
        elif a == "--skip-test":
            skip_test = True
            i += 1
        elif a == "--cloud":
            # Read below as is_cloud. The parser used to reject it as an unknown option (#1780).
            i += 1
        else:
            print(_unknown_connect_arg(a), file=sys.stderr)
            return 2

    if key is None:
        try:
            key = getpass.getpass("Paste the leader's API key (hidden input): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nAborted.", file=sys.stderr)
            return 1
    if not key:
        print("✗ API key required.", file=sys.stderr)
        return 1
    # API keys are used as HTTP Bearer tokens — headers must be latin-1 encodable.
    # Catches accidental paste of decorative output (e.g. "✓ key: sk-..." lines).
    try:
        key.encode("latin-1")
    except UnicodeEncodeError:
        print(
            "✗ API key contains non-ASCII characters — likely pasted from\n"
            "  decorative output (e.g. a line starting with ✓). Paste only the\n"
            "  key string itself, or re-run `maxim tunnel key export` on the\n"
            "  leader and copy the value after `=`.",
            file=sys.stderr,
        )
        return 1

    # Peer connections are to your own infrastructure (leader behind a
    # tunnel), so is_cloud defaults to False. --cloud only records that the
    # URL is public-facing, in peer.yml; nothing routes on it (#1780).
    is_cloud = "--cloud" in argv

    print()
    print("─" * 62)
    print(f"  Peer connect — {url}")
    print("─" * 62)

    # Verify connectivity (unless skipped)
    if not skip_test:
        print("Verifying connection...")
        rc = _run_peer_test(url, key)
        if rc != 0:
            print()
            print("✗ Connection test failed. Config NOT saved.")
            print("  Use --skip-test to save anyway, or `maxim peer test <url>` to")
            print("  debug independently.")
            return 1

    # Save config — IM5 fold dual-write (config_unification.md C4):
    # writes to BOTH config.json::lanes.large.* (canonical as of 1.0)
    # AND peer.yml (deprecated compat through 1.x, retired in 2.0). The
    # dual-write keeps shell scripts and hand-greps that still expect
    # peer.yml working during the deprecation window.
    # config.json first: a refused write (a newer file, a migration that cannot be prepared) leaves peer.yml and
    # the key file as they were.
    cfg = PeerConfig(url=url, api_key=key, model=model, is_cloud=is_cloud)
    try:
        config_json_path = _write_lane_to_config_json(url, key, model, is_cloud)
    except ConfigurationError as e:
        _print_config_refusal(e)
        return 2
    except OSError as e:
        _print_config_write_failed(e)
        return 1
    mirrored = _mirror_mesh_key_file(key)
    peer_path = write_peer_config(cfg)

    # New URL: drop any cached probe outcomes so the next startup re-probes
    # the freshly-configured leader instead of trusting a stale entry from
    # whatever was previously connected.
    _clear_probe_cache()
    print()
    print(f"✓ Saved lane routing to {config_json_path}")
    print(f"  (also wrote {peer_path} for 1.x back-compat — retired in 2.0)")
    print(f"  url:      {url}")
    print(f"  api_key:  {truncate_key(key)}")
    if model:
        print(f"  model:    {model}")
    if is_cloud:
        print("  is_cloud: true (peer.yml only; cloud-provider routing is unchanged)")
    print()
    print("Maxim sends its model calls through the large lane, which now points at this")
    print("leader (the medium and small lanes serve no model calls). If the leader is")
    print("unreachable when maxim starts, the large lane runs locally instead.")
    print("You can now run `maxim` — it will auto-route to this leader.")
    print("A Maxim that is already running (`maxim serve` too) keeps its old model until you restart it.")
    return 0 if mirrored else 1


def _print_config_refusal(e: ConfigurationError) -> None:
    """Print a refused config write: the reason, then its fix when the error carries one."""
    print(f"✗ {e}", file=sys.stderr)
    fix = getattr(e, "fix_hint", None)
    if fix:
        print(f"  → {fix}", file=sys.stderr)


def _print_config_write_failed(e: OSError) -> None:
    """Print a config write that failed on I/O: the key file it staged was removed again, so nothing changed."""
    print(f"✗ config.json could not be written ({e.strerror or e}); nothing was changed.", file=sys.stderr)
    print("  → Make the config directory writable (or free disk space), then run the command again.", file=sys.stderr)


def _mirror_mesh_key_file(key: str) -> bool:
    """Copy the leader key into this machine's mesh-key file, once config.json has committed; False if that failed.

    Routed calls read the key file config.json names (written with the config, so a refused or failed write changes
    nothing). This copy is today's behaviour kept on purpose: the mesh-key file is shared by design (see owner note),
    and its own readers (``tunnel/keys.py``: doctor, ``maxim tunnel key show``, role detection) read it by name. A
    failure is reported with its fix, never swallowed.
    """
    from maxim.tunnel.keys import key_file_path
    from maxim.utils.atomic_io import atomic_write_secret

    path = key_file_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_secret(str(path), key.strip() + "\n")
    except OSError as e:
        print(
            f"⚠ config.json was saved, but the mesh-key file {path} could not be updated: {e.strerror or e}",
            file=sys.stderr,
        )
        print(
            f"  → Make {path} a writable file in a writable directory, then run `maxim peer key set` again.",
            file=sys.stderr,
        )
        return False
    return True


def _write_lane_to_config_json(url: str, key: str, model: str | None, is_cloud: bool):
    """Mirror peer.yml's data into ``config.json::lanes.large.*``.

    Writes the API key to a new mode-0600 key file beside config.json and stores its path in ``config.json``
    (:func:`maxim.runtime.config_writer.apply_mesh_setup`). The cross-confirmed I-3/IM3 fold forbids inline
    plaintext keys in config.json.

    Returns the path to ``config.json``.
    """
    from maxim.runtime.config_writer import apply_mesh_setup

    # The same write as the Console's mesh setup: a NEW mode-0600 key file named by config.json, written only once
    # every refusal has passed, so a refused or failed connect changes nothing; it also clears an earlier cloud choice.
    _, written = apply_mesh_setup(url, key.strip(), remote_model=model)
    # Post-implementation Executor I5 fold: do NOT flip cloud.enabled
    # based on the peer-connect ``--cloud`` flag.
    #
    # ``--cloud`` on `maxim peer connect` describes the URL: "this
    # leader URL is public-facing" (typically tunneled through
    # Cloudflare). ``config.json::cloud.enabled`` is a different
    # concept: cloud-LLM-PROVIDER opt-in (Claude/OpenAI/Groq/etc.)
    # with budget gate + redaction policy + max_lanes. Flipping
    # cloud.enabled silently activates the cloud-PROVIDER routing
    # path for a leader URL — wrong semantics. The IM5 audit's
    # self-hosted classification (MAXIM_MAX_CLOUD_LANES=1 set when
    # lanes.large.remote_url resolves from config) is the correct
    # signal for "this URL is self-hosted infra, don't gate it as
    # cloud-provider."
    #
    # The ``is_cloud`` PeerConfig field is preserved in peer.yml for
    # back-compat with pre-C4 callers that branch on it.
    _ = is_cloud  # field intentionally not propagated to config.json

    return written


def _cmd_show() -> int:
    """Show the resolved peer config. C4 fold: reads config.json first,
    falls through to peer.yml for back-compat."""
    from maxim.runtime.config_loader import (
        config_path,
        load_config,
        resolve_api_key_ref,
    )

    try:
        cfg = load_config()
    except Exception:
        cfg = None

    if cfg is not None and cfg.lanes.large.remote_url:
        print(f"Lane routing (config.json): {config_path()}")
        print(f"  url:      {cfg.lanes.large.remote_url}")
        ref = cfg.lanes.large.remote_api_key_ref
        if ref:
            # Don't print the ref value or any derivation of the
            # resolved key. The verb's purpose is "is this peer
            # configured?" — the answer is yes/no/unresolvable. Use
            # `maxim peer key` to inspect the key value itself, or
            # `maxim config get lanes.large.remote_api_key_ref` to
            # inspect the reference path. Separating these surfaces
            # keeps `peer show` safe to run in screen-shared contexts.
            ref_kind = "keyring" if ref.startswith("keyring:") else "file"
            resolved = resolve_api_key_ref(ref)
            if resolved:
                print(f"  api_key:  ✓ configured via {ref_kind} reference")
            else:
                print(f"  api_key:  ✗ {ref_kind} reference unresolvable — `maxim doctor` for details")
        if cfg.lanes.large.remote_model:
            print(f"  model:    {cfg.lanes.large.remote_model}")
        from maxim.runtime.leader_report import cloud_report

        cloud_model = cloud_report(cfg)
        if cloud_model is not None:
            print(f"  ⚠ the large lane can send text to a cloud provider ({cloud_model.model}) instead.")
            print(f"    To use only this leader, {cloud_model.fix}")
        if cfg.cloud.enabled:
            print("  is_cloud: true (cloud.enabled in config.json)")
        # Also show peer.yml if present — operator wants to see drift
        peer = read_peer_config()
        if peer is not None:
            print()
            print(f"  ℹ peer.yml also present at {peer_config_path()} (deprecated compat)")
        return 0

    # Fall through to peer.yml compat-read
    peer = read_peer_config()
    if peer is None:
        print(f"No peer config at {peer_config_path()} or {config_path()}")
        print("Run: maxim peer connect <url>")
        return 1
    print(f"Peer config (deprecated peer.yml): {peer_config_path()}")
    print(f"  url:      {peer.url}")
    # Don't print the key value or any derivation. The verb's purpose
    # is "is this peer configured?" — use `maxim peer key` for the
    # value itself. Same rationale as the config.json::lanes.large
    # path above.
    print("  api_key:  ✓ configured (use `maxim peer key` to inspect)")
    if peer.model:
        print(f"  model:    {peer.model}")
    if peer.is_cloud:
        print("  is_cloud: true")
    print()
    print("⚠ peer.yml is deprecated as of 1.0. Run `maxim peer connect <url>` to")
    print("  migrate to config.json. peer.yml will be retired in 2.0.")
    return 0


def _cmd_forget() -> int:
    """C4 fold: delete BOTH config.json::lanes.large.* AND peer.yml."""
    from maxim.runtime.config_loader import config_path, load_config
    from maxim.runtime.config_writer import set_field

    removed_any = False

    # Clear config.json lane routing — pass None directly (set_field
    # accepts typed None, which writes a null field).
    try:
        cfg = load_config()
        if cfg.lanes.large.remote_url or cfg.lanes.large.remote_api_key_ref:
            set_field("lanes.large.remote_url", None)
            set_field("lanes.large.remote_api_key_ref", None)
            set_field("lanes.large.remote_model", None)
            print(f"✓ Cleared lanes.large.* in {config_path()}")
            removed_any = True
    except Exception as e:
        print(f"⚠ Could not clear config.json lanes: {e}")

    # Delete peer.yml — back-compat removal preserves the operator's
    # expected "Removed peer config" message for tests + scripts.
    if delete_peer_config():
        _clear_probe_cache()
        print(f"✓ Removed peer config: {peer_config_path()}")
        removed_any = True

    if not removed_any:
        print(f"No peer config to remove at {peer_config_path()}")
        return 1
    return 0


# ─── key ─────────────────────────────────────────────────────────────────


def _cmd_key(argv: list[str]) -> int:
    """Print or update the stored API key.

    maxim peer key          — print the raw key (for piping/export)
    maxim peer key set KEY  — update the key in-place (validates, preserves 0600)

    C4 fold: prefers config.json::lanes.large.remote_api_key_ref;
    falls through to peer.yml::api_key for back-compat.
    """
    if argv and argv[0] == "set":
        return _cmd_key_set(argv[1:])

    # Default: print the raw key. Prefer config.json's resolved
    # api_key_ref path; fall through to peer.yml for back-compat.
    from maxim.runtime.config_loader import load_config, resolve_api_key_ref

    try:
        cfg = load_config()
        ref = cfg.lanes.large.remote_api_key_ref
        if ref:
            resolved = resolve_api_key_ref(ref)
            if resolved:
                # Documented intentional: `maxim peer key` prints the
                # raw key to stdout for piping/export idioms like
                # `export KEY=$(maxim peer key)`. Operator's
                # responsibility to use it in trusted contexts.
                print(resolved)  # lgtm [py/clear-text-logging-sensitive-data]
                return 0
    except Exception:
        pass

    peer = read_peer_config()
    if peer is None:
        print("No peer config found.", file=sys.stderr)
        print("Run: maxim peer connect <url>", file=sys.stderr)
        return 1
    # Documented intentional — see above.
    print(peer.api_key)  # lgtm [py/clear-text-logging-sensitive-data]
    return 0


def _cmd_key_set(argv: list[str]) -> int:
    """Update the API key in the existing peer config."""
    from maxim.exceptions import PeerYmlMigrationUnavailable
    from maxim.peer.config import read_peer_config_or_raise

    try:
        cfg = read_peer_config_or_raise()
    except ConfigurationError as e:
        _print_config_refusal(e)
        return 2
    except (OSError, UnicodeDecodeError) as e:
        reason = "it is not UTF-8 text" if isinstance(e, UnicodeDecodeError) else e.strerror or type(e).__name__
        print(f"✗ peer.yml exists but cannot be read: {reason}", file=sys.stderr)
        print(f"  → {PeerYmlMigrationUnavailable.fix_hint}", file=sys.stderr)
        return 2
    if cfg is None:
        print("No peer config found — run `maxim peer connect <url>` first.", file=sys.stderr)
        return 1

    # Get key from argument or prompt
    if argv and argv[0] not in ("-h", "--help"):
        key = argv[0].strip()
    else:
        if argv and argv[0] in ("-h", "--help"):
            print("Usage: maxim peer key set <api-key>")
            print("       maxim peer key set          (prompts for key)")
            return 0
        try:
            key = getpass.getpass("Paste the new API key (hidden input): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nAborted.", file=sys.stderr)
            return 1

    if not key:
        print("✗ API key required.", file=sys.stderr)
        return 1

    # Validate: Bearer tokens must be latin-1 encodable (HTTP header constraint)
    try:
        key.encode("latin-1")
    except UnicodeEncodeError:
        print(
            "✗ API key contains non-ASCII characters — likely pasted from\n"
            "  decorative output. Paste only the raw key string.",
            file=sys.stderr,
        )
        return 1

    # config.json first: the large lane points at a NEW key file written with it, so a refused or failed write
    # changes nothing; then the mesh-key file and peer.yml (compat — preserves url/model/is_cloud).
    from maxim.runtime.config_writer import save_leader_key

    try:
        key_path = save_leader_key(key, ref="lanes.large.remote_api_key_ref", leader_url=cfg.url)
    except ConfigurationError as e:
        _print_config_refusal(e)
        return 2
    except OSError as e:
        _print_config_write_failed(e)
        return 1
    mirrored = _mirror_mesh_key_file(key)
    updated = PeerConfig(url=cfg.url, api_key=key, model=cfg.model, is_cloud=cfg.is_cloud)
    peer_path = write_peer_config(updated)
    print(f"✓ API key updated in {key_path} (named by config.json)")
    print(f"  (also wrote {peer_path} for 1.x back-compat)")
    print(f"  key: {truncate_key(key)}")
    return 0 if mirrored else 1


# ─── helpers ──────────────────────────────────────────────────────────────


def _request_with_retry(
    url: str,
    *,
    method: str = "GET",
    headers: dict | None = None,
    body: bytes | None = None,
    timeout: float = 10.0,
    max_retries: int = 3,
    base_backoff: float = 1.0,
) -> bytes | None:
    """Make an HTTP request with exponential backoff on transient failures.

    Returns response body on success, None on failure after all retries.
    """
    import time

    from maxim.utils import http as _http

    for attempt in range(max_retries + 1):
        try:
            resp = _http.fetch_url(
                url,
                method=method,
                headers=headers or {},
                content=body,
                timeout=_http.TimeoutPolicy(
                    connect_s=min(timeout, 3.0),
                    read_s=timeout,
                    pool_s=timeout + 1.0,
                ),
            )
            return resp.content
        except _http.HTTPRateLimited:
            if attempt < max_retries:
                time.sleep(base_backoff * (2**attempt))
                continue
            return None
        except _http.HTTPServerError as e:
            if e.status in (502, 503) and attempt < max_retries:
                time.sleep(base_backoff * (2**attempt))
                continue
            return None
        except (_http.HTTPError, OSError):
            if attempt < max_retries:
                time.sleep(base_backoff * (2**attempt))
                continue
            return None
    return None


def _check_proxy_ping(base_url: str, key: str | None = None, *, verbose: bool = False) -> dict | None:
    """Probe /v1/debug/ping to verify the tunnel reaches LeaderProxy.

    Returns the ping response dict, or None if the probe fails.
    """
    from maxim.utils import http as _http

    endpoint = f"{base_url}/v1/debug/ping"
    headers: dict[str, str] = {}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    try:
        resp = _http.fetch_url(
            endpoint,
            method="GET",
            headers=headers,
            timeout=_http.TimeoutPolicy(connect_s=2.0, read_s=5.0, pool_s=6.0),
        )
        return resp.json()
    except _http.HTTPError as e:
        if verbose:
            tag = str(e.status) if e.status else type(e).__name__
            print(f"[{tag}]", end="", flush=True)
        return None
    except Exception as e:
        if verbose:
            print(f"[{type(e).__name__}]", end="", flush=True)
        return None


def _is_public_url(url: str) -> bool:
    """Mirror lane_backends._is_cloud_url but avoid importing runtime here."""
    from urllib.parse import urlparse
    import socket

    try:
        parsed = urlparse(url)
    except Exception:
        return True
    host = parsed.hostname or ""
    if not host:
        return False
    try:
        import ipaddress

        addr = ipaddress.ip_address(host)
        return not (addr.is_private or addr.is_loopback or addr.is_link_local or addr.is_reserved)
    except ValueError:
        pass
    if host.lower() in ("localhost", "local.home", "local"):
        return False
    try:
        addrinfos = socket.getaddrinfo(host, None, proto=socket.IPPROTO_TCP)
    except Exception:
        return True  # fail-safe: treat as public if we can't resolve
    for info in addrinfos:
        ip = info[4][0]
        try:
            import ipaddress

            addr = ipaddress.ip_address(ip)
            if not (addr.is_private or addr.is_loopback or addr.is_link_local or addr.is_reserved):
                return True
        except ValueError:
            return True
    return False


def _run_peer_test(url: str, key: str) -> int:
    """Run the existing `maxim peer test` checks against ``url`` with the key being connected with.

    Called directly, not through ``run_peer_subcommand``: an argument list would hold the URL, which the checks print,
    next to the key, which they never do, and static analysis (CodeQL) then reports every printed URL as a key.
    """
    from maxim.doctor.cli import _peer_test

    return _peer_test(url, key=key, model=None)


def _cmd_update(argv: list[str]) -> int:
    """Update the leader via pip (default) or git (--dev).

    Plan 4 C3.5 + peer_update_pip_mode plan: HTTP wire-level logic lives
    in :func:`maxim.peer.admin_core.update_on_target`. This function
    handles arg parsing and URL/key resolution only.

    Usage::

        maxim peer update                     # auto-detect (pip or git)
        maxim peer update --dry-run           # preview only
        maxim peer update --version 0.3.1     # pin PyPI version
        maxim peer update --dev               # force git mode (origin/main)
        maxim peer update --dev feat/foo      # force git mode (origin/feat/foo)
        maxim peer update --dev --force       # stash dirty tree first
    """
    from maxim.peer.admin_core import update_on_target

    url: str | None = None
    key: str | None = None
    branch = "main"
    dry_run = False
    force = False
    mode = "auto"
    version: str | None = None

    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--branch":
            i += 1
            branch = argv[i] if i < len(argv) else "main"
        elif a == "--dev":
            mode = "dev"
            # Next non-flag arg is the branch
            if i + 1 < len(argv) and not argv[i + 1].startswith("-"):
                i += 1
                branch = argv[i]
        elif a == "--version":
            i += 1
            version = argv[i] if i < len(argv) else None
        elif a in ("--dry-run", "--preview"):
            dry_run = True
        elif a in ("--force", "-f"):
            force = True
        elif a.startswith("http"):
            url = a
        i += 1

    # ── Client-side validation ───────────────────────────────────────
    if version and mode == "dev":
        print("--version and --dev are mutually exclusive.", file=sys.stderr)
        print("  Use --version for pip updates, --dev <branch> for git.", file=sys.stderr)
        return 1

    if url is None:
        cfg = read_peer_config()
        if cfg is None:
            print("No peer config. Provide a URL: maxim peer update <url>", file=sys.stderr)
            return 1
        url = cfg.url
        key = cfg.api_key

    return update_on_target(
        url,
        key,
        branch=branch,
        dry_run=dry_run,
        force=force,
        mode=mode,
        version=version,
    )


def _cmd_restart(argv: list[str]) -> int:
    """Soft-restart maxim on the leader.

    Plan 4 C3.5: HTTP wire-level logic moved to
    :func:`maxim.peer.admin_core.restart_on_target`. This function
    handles arg parsing and URL/key resolution only.
    """
    from maxim.peer.admin_core import restart_on_target

    url: str | None = None
    key: str | None = None

    for a in argv:
        if a.startswith("http"):
            url = a

    if url is None:
        cfg = read_peer_config()
        if cfg is None:
            print("No peer config. Provide a URL: maxim peer restart <url>", file=sys.stderr)
            return 1
        url = cfg.url
        key = cfg.api_key

    return restart_on_target(url, key)


def _cmd_llm_status(argv: list[str]) -> int:
    """Show what LLM model is running on the leader."""
    from maxim.utils import http as _http

    url: str | None = None
    key: str | None = None
    for a in argv:
        if a.startswith("http"):
            url = a

    if url is None:
        cfg = read_peer_config()
        if cfg is None:
            print("No peer config. Provide a URL.", file=sys.stderr)
            return 1
        url = cfg.url
        key = cfg.api_key

    base = url.rstrip("/")
    if base.endswith("/v1"):
        base = base[:-3]

    # Debug routes need the key (2026-10-14: the leader no longer trusts a
    # loopback peer, and a tunnel delivers every request from localhost).
    try:
        resp = _http.fetch_url(
            f"{base}/v1/debug/status",
            method="GET",
            headers={"Authorization": f"Bearer {key}"} if key else {},
            timeout=_http.TimeoutPolicy(connect_s=2.0, read_s=10.0, pool_s=12.0),
        )
        data = resp.json()
    except Exception as e:
        print(f"  Failed to query leader: {e}", file=sys.stderr)
        return 1

    model = data.get("llm_model") or data.get("active_model") or "unknown"
    maxim_uptime = data.get("maxim_uptime_s", data.get("uptime_s", 0))
    llm_uptime = data.get("llm_uptime_s")
    gpu = data.get("gpu") or {}
    gpu_util = gpu.get("utilization", "?")
    gpu_mem = gpu.get("memory_used", "?")
    gpu_total = gpu.get("memory_total", "?")
    lane = data.get("infer_lane") or {}

    print("  Leader status:")
    print(f"    Maxim uptime:  {int(maxim_uptime)}s")
    print(f"    LLM model:     {model}")
    if llm_uptime is not None:
        print(f"    LLM uptime:    {int(llm_uptime)}s")
    else:
        print("    LLM uptime:    n/a")
    if isinstance(gpu_util, (int, float)):
        print(f"    GPU:           {gpu_util}% util, {gpu_mem}/{gpu_total} MB VRAM")
    if lane:
        reqs = lane.get("total_requests", 0)
        in_flight = lane.get("in_flight", 0)
        latency = lane.get("avg_latency_ms")
        latency_str = f"{latency}ms" if latency is not None else "n/a"
        print(f"    Infer lane:    {reqs} requests, {in_flight} in-flight, avg {latency_str}")
    return 0


def _cmd_llm(argv: list[str]) -> int:
    """Hot-swap the LLM model on the leader.

    Plan 4 C3.6: HTTP wire-level logic moved to
    :func:`maxim.peer.admin_core.llm_swap_on_target`. This function
    handles arg parsing, --status subcommand, and URL/key resolution.
    """
    from maxim.peer.admin_core import llm_swap_on_target

    if not argv or argv[0] in ("-h", "--help"):
        print("Usage: maxim peer llm <model> [url]")
        print("       maxim peer llm --status [url]")
        print()
        print("Hot-swap the LLM running on the leader's llama-cpp-server.")
        print("Stops the current model, loads the new one, and health-checks.")
        print()
        print("Options:")
        print("  --status         Show what model is currently running on the leader")
        print()
        print("Examples:")
        print("  maxim peer llm qwen2.5-14b")
        print("  maxim peer llm mistral-7b")
        print("  maxim peer llm --status")
        return 0

    # Check for --status flag
    if "--status" in argv:
        return _cmd_llm_status([a for a in argv if a != "--status"])

    model = argv[0]
    url: str | None = None
    key: str | None = None

    for a in argv[1:]:
        if a.startswith("http"):
            url = a

    if url is None:
        cfg = read_peer_config()
        if cfg is None:
            print("No peer config. Provide a URL: maxim peer llm <model> <url>", file=sys.stderr)
            return 1
        url = cfg.url
        key = cfg.api_key

    return llm_swap_on_target(url, key, model)


def _cmd_version(argv: list[str]) -> int:
    """Show local and leader maxim version."""
    from maxim import get_version_info
    from maxim.utils import http as _http

    local = get_version_info()
    print(f"Local:  v{local['version']}", end="")
    if local.get("git_hash"):
        print(f" ({local['git_hash']})", end="")
    print()
    if local.get("git_message"):
        print(f"        {local['git_message']}")

    # Query leader
    url: str | None = None
    key: str | None = None

    for a in argv:
        if a.startswith("http"):
            url = a

    if url is None:
        cfg = read_peer_config()
        if cfg is None:
            return 0  # No leader configured, just show local
        url = cfg.url
        key = cfg.api_key

    base = url.rstrip("/")
    if base.endswith("/v1"):
        base = base[:-3]
    endpoint = f"{base}/v1/debug/version"

    headers: dict[str, str] = {}
    if key:
        headers["Authorization"] = f"Bearer {key}"

    try:
        resp = _http.fetch_url(
            endpoint,
            method="GET",
            headers=headers,
            timeout=_http.TimeoutPolicy(connect_s=2.0, read_s=10.0, pool_s=12.0),
        )
        data = resp.json()
    except Exception as e:
        print(f"Leader: (unreachable: {e})")
        return 1

    print(f"Leader: v{data.get('version', '?')}", end="")
    if data.get("git_hash"):
        print(f" ({data['git_hash']})", end="")
    print()
    if data.get("git_message"):
        print(f"        {data['git_message']}")

    # Highlight version mismatch
    if local.get("git_hash") and data.get("git_hash"):
        if local["git_hash"] != data["git_hash"]:
            print()
            print("  Version mismatch! Run: maxim peer update && maxim peer restart")

    return 0


def _cmd_logs(argv: list[str]) -> int:
    """Tail logs from the leader via /v1/debug/logs (polling)."""
    import time
    from datetime import datetime

    from maxim.utils import http as _http

    url: str | None = None
    key: str | None = None
    follow = False
    poll_interval = 2.0
    limit = 50

    i = 0
    while i < len(argv):
        a = argv[i]
        if a in ("-f", "--follow"):
            follow = True
        elif a == "--interval" and i + 1 < len(argv):
            i += 1
            poll_interval = max(0.5, float(argv[i]))
        elif a == "--limit" and i + 1 < len(argv):
            i += 1
            limit = int(argv[i])
        elif a.startswith("http"):
            url = a
        i += 1

    if url is None:
        cfg = read_peer_config()
        if cfg is None:
            print("No peer config. Provide a URL: maxim peer logs <url>", file=sys.stderr)
            return 1
        url = cfg.url
        key = cfg.api_key

    base = url.rstrip("/")
    if base.endswith("/v1"):
        base = base[:-3]

    since_seq = -1

    def _fetch(seq: int, n: int) -> dict | None:
        endpoint = f"{base}/v1/debug/logs?since_seq={seq}&limit={n}"
        headers: dict[str, str] = {}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        try:
            resp = _http.fetch_url(
                endpoint,
                method="GET",
                headers=headers,
                timeout=_http.TimeoutPolicy(connect_s=2.0, read_s=10.0, pool_s=12.0),
            )
            return resp.json()
        except _http.HTTPError as e:
            print(f"  Error: HTTP {e.status}", file=sys.stderr)
            return None
        except Exception as e:
            print(f"  Connection error: {e}", file=sys.stderr)
            return None

    def _print_entry(entry: dict) -> None:
        ts = datetime.fromtimestamp(entry["ts"]).strftime("%H:%M:%S.%f")[:-3]
        level = entry.get("level", "?")
        logger_name = entry.get("logger", "")
        # Shorten logger name: maxim.runtime.foo → runtime.foo
        if logger_name.startswith("maxim."):
            logger_name = logger_name[6:]
        msg = entry.get("message", "")

        # Color by level
        level_colors = {"ERROR": "\033[31m", "WARNING": "\033[33m", "INFO": "\033[36m", "DEBUG": "\033[90m"}
        color = level_colors.get(level, "")
        reset = "\033[0m" if color else ""

        print(f"{color}{ts} [{level:<7}] [{logger_name}] {msg}{reset}")

    # Initial fetch
    data = _fetch(since_seq, limit)
    if data is None:
        return 1

    for entry in data.get("entries", []):
        _print_entry(entry)
    since_seq = data.get("latest_seq", since_seq)

    if not follow:
        return 0

    # Follow mode — poll until Ctrl+C (with backoff on failure)
    print(f"\n--- Following (poll every {poll_interval}s, Ctrl+C to stop) ---\n")
    consecutive_failures = 0
    max_backoff = 30.0
    try:
        while True:
            if consecutive_failures > 0:
                backoff = min(poll_interval * (2**consecutive_failures), max_backoff)
                time.sleep(backoff)
            else:
                time.sleep(poll_interval)
            data = _fetch(since_seq, 200)
            if data is None:
                consecutive_failures += 1
                if consecutive_failures == 1:
                    print("  (leader unreachable — backing off)")
                continue
            if consecutive_failures > 0:
                print("  (reconnected)")
            consecutive_failures = 0
            for entry in data.get("entries", []):
                _print_entry(entry)
            since_seq = data.get("latest_seq", since_seq)
    except KeyboardInterrupt:
        print("\n  Stopped.")
        return 0


# ─── install ─────────────────────────────────────────────────────────────

# Plan 4 C3.3 fold: the shared install core (KNOWN_EXTRAS,
# classify_install_tokens, install_on_target) lives in
# :mod:`maxim.peer.install_core` so both this verb and the mesh-aware
# ``maxim peer --node <name> install`` verb can import from the same
# leaf module without inverting the cli → mesh_cli coupling direction.
# A CI grep in ``.github/workflows/test.yml`` locks the admin-install
# endpoint string to the core module — see install_core's module
# docstring for the full allow-list rationale.
from maxim.peer.install_core import (
    KNOWN_EXTRAS,
    _looks_like_url,
    classify_install_tokens,
    install_on_target,
)


def _cmd_install(argv: list[str]) -> int:
    """``maxim peer install <extras_or_packages> [url]`` — install on
    the connected leader (or the URL passed positionally).

    Usage:
        maxim peer install semantic
        maxim peer install semantic,llm-torch
        maxim peer install sentence-transformers   # raw pip package
        maxim peer install semantic https://other-leader.example.com/v1

    Plan 4 C3.3: this verb is the no-mesh.yml fallback for the
    positional-URL path. The mesh-aware form is
    ``maxim peer --node <name> install <extras>``, which composes
    drain → install → resume around the same
    :func:`maxim.peer.install_core.install_on_target` core.
    """
    url: str | None = None
    raw_tokens: list[str] = []

    for arg in argv:
        if _looks_like_url(arg):
            # Fold I3: was ``arg.startswith("http")`` which
            # false-positives on httpx / http-client / httpie.
            # ``_looks_like_url`` requires ``"://"``.
            url = arg
        elif arg.startswith("--"):
            pass  # future flags
        else:
            # Could be comma-separated extras or raw package names
            raw_tokens.extend(arg.split(","))

    if not raw_tokens:
        print("Usage: maxim peer install <extras_or_packages>", file=sys.stderr)
        print("  extras: " + ", ".join(sorted(KNOWN_EXTRAS)), file=sys.stderr)
        print("  Example: maxim peer install semantic", file=sys.stderr)
        print("  Example: maxim peer install sentence-transformers", file=sys.stderr)
        return 2

    key: str | None = None
    if url is None:
        cfg = read_peer_config()
        if cfg is None:
            print("No peer config. Run: maxim peer connect <leader-url>", file=sys.stderr)
            return 1
        url = cfg.url
        key = cfg.api_key

    extras, packages = classify_install_tokens(raw_tokens)
    return install_on_target(url, key, extras, packages)


# ─── deps ────────────────────────────────────────────────────────────────


def _cmd_deps(argv: list[str]) -> int:
    """Show installed packages on leader via /v1/debug/deps."""
    from maxim.utils import http as _http

    url: str | None = None
    key: str | None = None

    for arg in argv:
        if arg.startswith("http"):
            url = arg

    if url is None:
        cfg = read_peer_config()
        if cfg is None:
            print("No peer config. Run: maxim peer connect <leader-url>", file=sys.stderr)
            return 1
        url = cfg.url
        key = cfg.api_key

    base = url.rstrip("/")
    if base.endswith("/v1"):
        base = base[:-3]

    endpoint = f"{base}/v1/debug/deps"
    headers: dict[str, str] = {}
    if key:
        headers["Authorization"] = f"Bearer {key}"

    try:
        resp = _http.fetch_url(
            endpoint,
            method="GET",
            headers=headers,
            timeout=_http.TimeoutPolicy(connect_s=3.0, read_s=30.0, pool_s=33.0),
        )
        data = resp.json()
    except _http.HTTPError as e:
        if e.status == 404:
            print(
                "Leader does not support deps endpoint (update leader first).",
                file=sys.stderr,
            )
        elif e.status == 401:
            print("Authentication failed.", file=sys.stderr)
        else:
            print(f"Failed (HTTP {e.status})", file=sys.stderr)
        return 1
    except Exception as e:
        print(f"Failed: {e}", file=sys.stderr)
        return 1

    packages = data.get("packages", {})
    extras = data.get("extras", {})

    if extras:
        print("Installed extras:")
        for name, installed in sorted(extras.items()):
            status = "installed" if installed else "not installed"
            print(f"  [{name}] {status}")
        print()

    if packages:
        print("Key packages:")
        for name, version in sorted(packages.items()):
            print(f"  {name}=={version}")

    return 0


__all__ = ["run_peer_connect_subcommand"]
