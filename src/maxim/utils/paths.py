"""Centralized path resolution for Maxim data files.

Two categories of data:

1. **Bundled defaults** — shipped inside the wheel at ``src/maxim/_data/``.
   Read-only templates, seed components, seed encounters.
   Accessed via :func:`bundled_data`.

2. **User-generated data** — written at runtime to ``~/.maxim/`` (or
   ``$MAXIM_DATA_HOME``).  Memories, sim reports, learned state, plans,
   downloaded models.  Accessed via :func:`data_home`.

Every module that previously did ``Path("data/util/foo.json")`` should
use one of these helpers instead so that ``pip install pymaxim`` works
outside a repo checkout.

It also owns Maxim's declarative config directory, :func:`maxim_config_dir`
(``peer.yml``, ``mesh.yml``, ``profiles.yml``, ``config.json``, the key files), and
the one system path Maxim reads outside its own data:
:func:`cloudflared_system_dir` (the user-side ``~/.cloudflared/config.yml``
is ``tunnel/config.py::CONFIG_PATH``).

Environment variables:
    MAXIM_DATA_HOME  Override user data directory (default ``~/.maxim``)
    MAXIM_CLOUDFLARED_SYSTEM_DIR  Override the system cloudflared config directory (default ``/etc/cloudflared``)
    MAXIM_LLM_SPAWN_RECORD_DIR  Override the LLM spawn-record directory (default ``<passwd home>/.maxim/run/llm_server``)
"""

from __future__ import annotations

import errno
import logging
import os
import platform
import stat
import sys
from pathlib import Path

from maxim.exceptions import ConfigDirUnreadable

# Defined in maxim.exceptions (MaximMemoryError + ValueError, #932); importable from here as before.
from maxim.exceptions import RunDirAmbiguous, RunDirNotFound  # noqa: F401


def config_file_present(path: Path) -> bool:
    """Whether the operator config file at ``path`` exists as a regular file; raises when that cannot be told.

    The probe for every file in the declarative config dir (``config.json``, ``profiles.yml``, ``peer.yml``,
    ``mesh.yml``, ``hive.json``). Only a missing file (or a missing parent) is False, as is something that is not a
    regular file, matching ``Path.is_file``. A path that cannot be stat'd (an unreadable ``~/.config/maxim``) raises
    :class:`~maxim.exceptions.ConfigDirUnreadable` (a ``ConfigurationError``) naming the fix (#1403): ``Path.is_file``
    raises a raw ``PermissionError`` there on Python <=3.13 and returns False on 3.14, which silently drops the
    operator's config. Key files use ``tunnel/keys.py::key_exists`` instead, whose unstat-able path counts as present
    (its callers then read through the strict reader and report the reason).
    """
    try:
        st = os.stat(path)
    except (FileNotFoundError, NotADirectoryError):
        return False
    except OSError as e:
        raise ConfigDirUnreadable(_unreadable_config_message(path, e)) from e
    return stat.S_ISREG(st.st_mode)


def _unreadable_config_message(path: Path, err: OSError) -> str:
    """Name what failed and, for a permission error, the directory that blocks it: the nearest ancestor this
    process cannot enter, which is not always the file's own directory (``~/.config`` itself may be locked)."""
    msg = f"cannot read {path} ({err.strerror or type(err).__name__})"
    if err.errno not in (errno.EACCES, errno.EPERM):
        return msg
    blocker = next((d for d in reversed(path.parents) if not os.access(d, os.X_OK)), path.parent)
    return f"{msg}; {blocker} is not accessible: chmod 700 {blocker}"


def maxim_config_dir() -> Path:
    """Maxim's declarative config directory: ``%APPDATA%\\maxim`` on Windows (``~/AppData/Roaming/maxim`` when
    ``APPDATA`` is unset or empty), else ``$XDG_CONFIG_HOME/maxim`` (``~/.config/maxim`` when unset or empty).

    The ONE resolver of that directory (#1806 PR 0, A1): ``peer.yml``, ``mesh.yml``, ``profiles.yml``, ``config.json``
    and the key files (``api_key``, ``console_token``) all resolve through it, and so does the file tools'
    control-plane write deny (``tools/base.py::_control_plane_roots``), which is only as good as this agreement.
    Read on each call, never cached, never created. Guard: ``tests/unit/test_1806_pr0_config_dir_agreement.py``.
    """
    if platform.system() == "Windows":
        appdata = os.environ.get("APPDATA")
        base = Path(appdata) if appdata else Path.home() / "AppData" / "Roaming"
        return base / "maxim"
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg) if xdg else Path.home() / ".config"
    return base / "maxim"


_DEFAULT_CLOUDFLARED_SYSTEM_DIR = Path("/etc/cloudflared")


def cloudflared_system_dir() -> Path:
    """The system cloudflared config directory: ``/etc/cloudflared``, or ``$MAXIM_CLOUDFLARED_SYSTEM_DIR``.

    The ONE reader of that path. Role detection's rank 4 (``runtime/role.py``), the tunnel spawner
    (``tunnel/daemon_spawner.py``) and the doctor's sync check (``doctor/checks.py``) all go through it. Read on each
    call, never cached, so the override reaches every reader, including a child process that inherits it.
    ``tests/conftest.py`` points the override into its isolation root at import, beside ``HOME``: a leader dev box's
    real tunnel config otherwise made every role-dependent test resolve ``leader`` (2026-11-05). conftest also REBINDS
    the module global ``_DEFAULT_CLOUDFLARED_SYSTEM_DIR`` to the same dir, so a test that strips the variable still
    never reads ``/etc``: keep the default a module-level name read here at call time, never inlined or captured
    (guard: ``tests/unit/test_cloudflared_system_dir_isolation.py``).

    The override is meant to be an absolute path (conftest's always is); a relative one resolves against the working
    directory at each read.
    """
    raw = os.environ.get("MAXIM_CLOUDFLARED_SYSTEM_DIR", "").strip()
    return Path(raw).expanduser() if raw else _DEFAULT_CLOUDFLARED_SYSTEM_DIR


# None: resolve from the passwd home at each call. tests/conftest.py rebinds it to its isolation dir.
_DEFAULT_LLM_SPAWN_RECORD_DIR: Path | None = None
_spawn_record_dir_error_logged = False


def llm_spawn_record_dir() -> Path | None:
    """Where maxim records the LLM servers it spawns: ``<passwd home>/.maxim/run/llm_server/``, or
    ``$MAXIM_LLM_SPAWN_RECORD_DIR`` (#1344 PR 3b, ``runtime/llm_spawn_record.py``).

    The ONE reader. It ignores ``HOME`` and ``MAXIM_DATA_HOME`` on purpose: a TCP port is box-wide, so a record that
    followed a per-run data home would be invisible to the operator's ``maxim llm reap`` (design round 5 D1). The home
    comes from ``pwd.getpwuid(os.getuid())``. None (no record is written, the command refuses) on native Windows, or
    when the passwd entry is missing or its home is ``/`` or does not exist: never a fallback to ``HOME``; that case
    logs one ERROR per process. ``tests/conftest.py`` exports the override into its isolation root and REBINDS
    ``_DEFAULT_LLM_SPAWN_RECORD_DIR``, so a test that strips the variable never reaches the developer's real records:
    keep the default a module-level name read here at call time (guard:
    ``tests/unit/test_llm_spawn_record_dir_isolation.py``).
    """
    if sys.platform == "win32":  # first: the override never turns records on natively (no getuid, no pidfd)
        return None
    raw = os.environ.get("MAXIM_LLM_SPAWN_RECORD_DIR", "").strip()
    if raw:
        try:
            return Path(raw).expanduser()
        except RuntimeError as e:  # `~nosuchuser/...`: unusable, like a missing passwd home (never raise to a spawner)
            _spawn_record_dir_unusable(f"MAXIM_LLM_SPAWN_RECORD_DIR={raw!r} cannot be expanded ({e})")
            return None
    if _DEFAULT_LLM_SPAWN_RECORD_DIR is not None:
        return _DEFAULT_LLM_SPAWN_RECORD_DIR
    import pwd

    try:
        pw_dir = pwd.getpwuid(os.getuid()).pw_dir
    except KeyError:
        pw_dir = ""
    if not pw_dir or pw_dir == "/" or not os.path.isdir(pw_dir):
        _spawn_record_dir_unusable(f"no usable passwd home for uid {os.getuid()} ({pw_dir!r})")
        return None
    return Path(pw_dir) / ".maxim" / "run" / "llm_server"


def _spawn_record_dir_unusable(why: str) -> None:
    """Log, once per process, that LLM spawn records are off and why."""
    global _spawn_record_dir_error_logged
    if not _spawn_record_dir_error_logged:
        _spawn_record_dir_error_logged = True
        logging.getLogger(__name__).error(
            "%s: LLM spawn records are off, so `maxim llm reap` cannot clean up a server this process spawns. Set "
            "MAXIM_LLM_SPAWN_RECORD_DIR to a usable directory to enable them.",
            why,
        )


# ---------------------------------------------------------------------------
# Bundled data (read-only, shipped in wheel)
# ---------------------------------------------------------------------------

_bundled_data_cache: Path | None = None


def bundled_data() -> Path:
    """Return path to package-bundled data directory (read-only defaults).

    This resolves to ``src/maxim/_data/`` during development and to the
    installed package's ``_data/`` directory after ``pip install``.
    Result is cached after first call.
    """
    global _bundled_data_cache
    if _bundled_data_cache is None:
        import importlib.resources

        _bundled_data_cache = Path(str(importlib.resources.files("maxim") / "_data"))
    return _bundled_data_cache


def bundled_templates() -> Path:
    """Shortcut for ``bundled_data() / "templates"``."""
    return bundled_data() / "templates"


def source_checkout_root(package_dir: str | None = None) -> str | None:
    """The source checkout Maxim runs from, or None for an installed package (#1806 PR 0 round 4 S1, #1825).

    ``package_dir`` is the ``maxim`` package directory (default: this one's). A checkout is ``<root>/src/maxim`` with
    ``<root>/pyproject.toml``; an installed wheel's ``site-packages/maxim`` has neither the ``src`` level nor the
    ``pyproject.toml``, so a config fallback "relative to the package" never lands in an arbitrary install directory.
    """
    package_dir = package_dir or os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
    src_dir = os.path.dirname(package_dir)
    root = os.path.dirname(src_dir)
    if os.path.basename(src_dir) != "src" or not os.path.isfile(os.path.join(root, "pyproject.toml")):
        return None
    return root


_launch_dir_warnings: set[str] = set()


def warn_ignored_launch_dir_config(
    filename: str,
    read_from: list[str],
    *,
    move_to: Path,
    launch_dirs: tuple[tuple[str, ...], ...] = (("data", "util"), ()),
    since: str = "#1825",
    using: str | None = None,
) -> None:
    """One WARNING per file name per process for a launch-directory config Maxim no longer reads (#1825).

    The launch directory is whatever directory Maxim was started from, so an agent (or a cloned repository) working
    there could plant a config. ``launch_dirs`` are the launch-directory subdirectories the reader used to read
    ``filename`` from (only those: a file the old order never read was never dropped); one that is itself in
    ``read_from`` (a source checkout started from its root, whose fallback is that same file) is read, not ignored,
    and gets no warning. A deleted launch directory has nothing to warn about. ``since`` names the change that
    stopped the read and ``using`` what is read instead, when the caller knows.
    """
    log = logging.getLogger(__name__)
    if filename in _launch_dir_warnings:
        return
    try:
        cwd = os.getcwd()
    except OSError as exc:
        log.debug("%s launch-directory check skipped: %s", filename, exc)
        return
    known = {os.path.realpath(path) for path in read_from if path}
    for parts in launch_dirs:
        path = os.path.join(cwd, *parts, filename)
        if os.path.isfile(path) and os.path.realpath(path) not in known:
            _launch_dir_warnings.add(filename)
            log.warning(
                "%s is NOT read (since %s Maxim reads no %s from the launch directory)%s. Move it to %s to use it.",
                path,
                since,
                filename,
                f"; {using}" if using else "",
                move_to,
            )
            return


# ---------------------------------------------------------------------------
# User data (read-write, created on first use)
# ---------------------------------------------------------------------------

_data_home_cache: Path | None = None


def data_home() -> Path:
    """Return user data directory, creating it on first access.

    Default: ``~/.maxim``.  Override with ``$MAXIM_DATA_HOME``.
    Result is cached after first call.  Call :func:`_reset_caches`
    to clear (used by tests that mock ``MAXIM_DATA_HOME``).
    """
    global _data_home_cache
    if _data_home_cache is not None:
        return _data_home_cache
    base = data_home_path()
    try:
        base.mkdir(parents=True, exist_ok=True)
    except PermissionError:
        import sys

        sys.exit(
            f"Error: Cannot create data directory: {base}\n"
            f"Fix: Check permissions, or set MAXIM_DATA_HOME to a writable path."
        )
    _data_home_cache = base
    return base


def data_home_path() -> Path:
    """Where :func:`data_home` is (or would be), WITHOUT creating it, caching it or exiting: the resolved home when
    there is one, else ``$MAXIM_DATA_HOME`` or ``~/.maxim``. For a reader that must leave the disk as it found it and
    never stop the process on an unwritable home: a run's start reading the advisory cache (#1295), a session lookup
    before anything made the data home (#932). Uncached, it reads ``MAXIM_DATA_HOME`` at each call until
    :func:`data_home` has run, so a process that changes the variable in between sees both homes."""
    if _data_home_cache is not None:
        return _data_home_cache
    raw = os.environ.get("MAXIM_DATA_HOME", "")
    return Path(raw) if raw else Path.home() / ".maxim"


def data_home_if_resolved() -> Path | None:
    """The data home :func:`data_home` has already resolved in this process, or None when it has not run yet.

    Never resolves, never creates a directory, never exits: for a reader (the file tools' control-plane deny) that
    must not have :func:`data_home`'s side effects.
    """
    return _data_home_cache


def _reset_caches() -> None:
    """Clear path caches.  Used by tests that mock ``MAXIM_DATA_HOME``."""
    global _bundled_data_cache, _data_home_cache
    _bundled_data_cache = None
    _data_home_cache = None


def user_config() -> Path:
    """User config overrides — ``~/.maxim/config/``."""
    p = data_home() / "config"
    p.mkdir(parents=True, exist_ok=True)
    return p


def user_memory() -> Path:
    """Memory persistence — ``~/.maxim/memory/``."""
    p = data_home() / _MEMORY
    p.mkdir(parents=True, exist_ok=True)
    return p


# The run directories a user names by ID. ``resolve_run_dir`` searches them and owns these names; the
# writers (sim_reports(), agent_data(), AgentFactory, load.agent, api.py's agent home) use the same
# constants, so a rename cannot leave the lookup behind.
_SIM_REPORTS = "sim_reports"
_AGENTS = "agents"
RUN_DIR_KINDS: dict[str, str] = {"sim": _SIM_REPORTS, "agent": _AGENTS}

# Every directory under the data home a writer persists an agent's stores in (#1337): one per agent under
# agents/ (AgentFactory, ``maxim.create.agent``); ``memory/`` (``user_memory()``, passed to ``build_bio_stack``
# by the Reachy runtime and ``maxim hive merge``); the sim orchestrator's ``orchestrator/``; and ``sessions/``,
# where ``maxim.run()``'s agent lived before #932. ``--clear-memory`` clears an agent's stores in each of them;
# ``tests/unit/test_clear_memory_1337.py`` fails when a writer that names its home statically (``user_memory()``,
# ``agent_data()``, ``data_home() / "<name>"``) builds one outside this list; a home held in a variable is not seen.
# In ``sessions/`` only the flat store files are an agent's; its ``<session_id>/`` recordings are not cleared.
_MEMORY = "memory"
_ORCHESTRATOR = "orchestrator"
_SESSIONS = "sessions"
AGENT_HOME_PATTERNS: tuple[str, ...] = (f"{_AGENTS}/*", _MEMORY, _ORCHESTRATOR, _SESSIONS)


def sim_reports() -> Path:
    """Simulation reports — ``~/.maxim/sim_reports/``."""
    p = data_home() / _SIM_REPORTS
    p.mkdir(parents=True, exist_ok=True)
    return p


def console_health_log() -> Path:
    """The console's health log — ``~/.maxim/console/health.jsonl``.

    Heartbeat snapshots (downsampled), stalls and swallowed-exception deltas,
    bounded to 7 days / 50 MB by ``console/health.py::HealthLog``. Declared here
    with the rest of the data layout; the directory is created by the writer.
    """
    return data_home() / "console" / "health.jsonl"


def model_dir() -> Path:
    """Downloaded models — ``~/.maxim/models/``."""
    p = data_home() / "models"
    p.mkdir(parents=True, exist_ok=True)
    return p


def agent_data(agent_id: str) -> Path:
    """Per-agent data directory — ``~/.maxim/agents/{agent_id}/``."""
    p = data_home() / _AGENTS / agent_id
    p.mkdir(parents=True, exist_ok=True)
    return p


# The agent loop's per-run state snapshots (#1264): their OWN root, outside ``agents/`` (which holds created-agent
# homes, ``maxim.create.agent`` / ``load.agent`` / ``resolve_run_dir``'s "agent" kind) and outside every agent home.
# ``--clear-memory`` clears it as a global path (``cli_utils._GLOBAL_PATHS["runtime_state"]``).
RUNTIME_STATE_DIR = "runtime_state"


def loop_state_dir(agent_name: str, *, root: str | os.PathLike[str] | None = None) -> Path:
    """A loop's runtime-state directory — ``<root or data_home()>/runtime_state/<agent_name>/`` (#1264).

    ``agent_name`` is ``runtime/loop_state.safe_agent_name(agent)`` (already one safe path segment). ``root`` is a
    data-home-shaped root a caller puts the state under instead of the data home (a sim's sandbox, a harness AUT's
    own home). Creates nothing: ``runtime/loop_state.claim_state_path`` makes the directory and the file, so a
    failure to create them is reported there, by the loop.
    """
    base = Path(root) if root is not None else data_home()
    return base / RUNTIME_STATE_DIR / agent_name


def benchmarks_dir() -> Path:
    """Benchmark output — ``~/.maxim/benchmarks/``."""
    p = data_home() / "benchmarks"
    p.mkdir(parents=True, exist_ok=True)
    return p


def provenance_dir() -> Path:
    """Provenance traces — ``~/.maxim/provenance/``."""
    p = data_home() / "provenance"
    p.mkdir(parents=True, exist_ok=True)
    return p


def sessions_dir() -> Path:
    """Live session recordings — ``~/.maxim/sessions/``."""
    p = data_home() / _SESSIONS
    p.mkdir(parents=True, exist_ok=True)
    return p


def planning_dir() -> Path:
    """Planning state — ``~/.maxim/planning/``."""
    p = data_home() / "planning"
    p.mkdir(parents=True, exist_ok=True)
    return p


# ---------------------------------------------------------------------------
# Convenience: resolve a config file with bundled fallback
# ---------------------------------------------------------------------------


def resolve_config(filename: str) -> Path:
    """Find a config file: check user config first, fall back to bundled.

    Args:
        filename: Config file name (e.g. ``"llm.json"``).

    Returns:
        Path to the file — user override if it exists, else bundled default.

    Raises:
        FileNotFoundError: If neither user nor bundled version exists.
    """
    user_path = user_config() / filename
    if user_path.is_file():
        return user_path

    bundled_path = bundled_templates() / filename
    if bundled_path.is_file():
        return bundled_path

    raise FileNotFoundError(
        f"Config file '{filename}' not found in {user_path} or {bundled_path}. "
        f"Copy a template from {bundled_templates()} to {user_config()} to get started."
    )


def store_file_path(path: str | os.PathLike[str]) -> str:
    """A persisted store's file path as the filesystem should see it: ``~`` expanded (#950).

    Every save/load of a memory store resolves its path through this, so ``~/...`` means the home
    directory wherever it is given -- a ``persistence_path``, a ``load()`` argument or a ``maxim.load``
    call -- and never a literal ``./~`` directory under the working directory.
    """
    return os.path.expanduser(os.fspath(path))


def resolve_user_state(relative_path: str) -> Path:
    """Resolve a user-state file path under ``~/.maxim/``.

    Creates parent directories as needed.  Use this for any file that was
    previously at ``data/util/foo.json`` — it becomes
    ``~/.maxim/foo.json``.

    Args:
        relative_path: Path relative to data_home, e.g. ``"util/nac_state.json"``
                        or ``"memory/hippocampus.json"``.
    """
    p = data_home() / relative_path
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def looks_like_run_path(raw: str) -> bool:
    """Whether a user's run argument is a PATH (only ever a path) rather than an ID (#932).

    A separator, a leading ``~`` or ``.``, or an absolute path. ``resolve_run_dir`` and the prefix search
    behind ``maxim.load.session`` share this one rule, so a path shape added here cannot turn into an ID
    prefix there.
    """
    return Path(raw).name != raw or raw.startswith(("~", ".")) or Path(raw).expanduser().is_absolute()


def resolve_run_dir(id_or_path: str, *, kinds: tuple[str, ...] = ("sim", "agent")) -> Path:
    """The directory a user means by ``id_or_path`` -- a simulation's or an agent's (1.3.1).

    **Not for request data.** A path-like argument returns ANY directory on disk, the CWD is searched
    first, and symlinks are followed out of the run roots — all correct for an operator's own CLI input,
    all wrong for a value a remote caller controls. Network surfaces resolve run ids through
    ``maxim.console.run_store.open_console_run`` instead.

    The ONE answer to "which directory is run X" for the CLI (several places used to answer it on their
    own, and the substrate CLI looked in a directory nothing writes). Creates no run directory. A simulation
    session named by a user goes through :func:`resolve_sim_session`, which adds a unique-prefix match.

    - Anything that looks like a path (a separator, absolute, ``~`` or ``.``-prefixed) is a path, only --
      so an ID that starts with a dot is never searched by ID; pass its path.
    - A bare ID is looked up in the working directory and, per ``kinds``, in ``<data home>/sim_reports/``
      (``"sim"``: a simulation's reports and AUT substrate) and ``<data home>/agents/`` (``"agent"``: a
      ``maxim.create.agent()`` home). Found in exactly one place, that is the answer.

    Raises ``RunDirAmbiguous`` when a bare ID is found in more than one place (a guess could write to the
    wrong run) and ``RunDirNotFound`` naming every place searched when it is found in none.
    """
    unknown = [k for k in kinds if k not in RUN_DIR_KINDS]
    if unknown or not kinds:
        raise ValueError(f"resolve_run_dir: kinds must be drawn from {sorted(RUN_DIR_KINDS)}, got {kinds!r}")
    raw = str(id_or_path).strip()
    if not raw:
        # Path("") is ".": an empty argument would otherwise name the working directory.
        raise RunDirNotFound("empty run id or path")
    as_path = Path(raw).expanduser()
    if looks_like_run_path(raw):
        if as_path.is_dir():
            return as_path.resolve()
        raise RunDirNotFound(f"directory not found: {as_path}")
    home = data_home_path()  # a lookup creates nothing, not even the data home (#932)
    places = [Path.cwd() / raw] + [home / RUN_DIR_KINDS[k] / raw for k in kinds]
    # De-duplicated: run from inside sim_reports/ (or agents/), the working directory IS the data-home hit.
    found = list(dict.fromkeys(place.resolve() for place in places if place.is_dir()))
    if len(found) == 1:
        return found[0]
    if found:
        listed = ", ".join(str(place) for place in found)
        raise RunDirAmbiguous(f"{raw!r} names more than one directory ({listed}); pass the path instead")
    listed = ", ".join(str(place) for place in places)
    raise RunDirNotFound(f"no directory named {raw!r}: looked in {listed}")


def _is_sim_session(directory: Path) -> bool:
    """Whether ``directory`` holds a simulation session's files: its ``report.json`` or an ``aut_*.json`` store."""
    return (directory / "report.json").is_file() or any(directory.glob("aut_*.json"))


def resolve_sim_session(id_or_path: str) -> Path:
    """The simulation session a user means by ``id_or_path``: :func:`resolve_run_dir` (``kinds=("sim",)``), then, for
    a bare ID that names no directory, the ONE session under ``<data home>/sim_reports/`` whose ID starts with it
    (``"20260408"`` matches ``"20260408_143022"``). ``maxim.load.session`` and ``--resume-sim`` share it, so both
    answer alike (#932, owner 2026-12-23). Creates no directory, the data home included.

    The answer must hold a session's files (``report.json`` or an ``aut_*.json`` store): any other directory, such as
    a same-named folder in the working directory, is not a session, and resuming it would start fresh in silence.

    Raises ``RunDirAmbiguous`` when the ID names more than one directory or is a prefix of more than one session (the
    message lists them; the newest used to win silently), and ``RunDirNotFound`` naming every place searched when
    nothing matches, or when the directory found holds no session.
    """
    try:
        found = resolve_run_dir(id_or_path, kinds=("sim",))
    except RunDirNotFound:
        raw = str(id_or_path).strip()
        reports = data_home_path() / _SIM_REPORTS
        if not raw or looks_like_run_path(raw) or not reports.is_dir():
            raise  # a path is only a path, and an empty or absent sim_reports/ has no prefix to match
        candidates = sorted(
            p for p in reports.iterdir() if p.is_dir() and p.name.startswith(raw) and _is_sim_session(p)
        )
        if len(candidates) > 1:
            listed = ", ".join(p.name for p in candidates)
            raise RunDirAmbiguous(
                f"{raw!r} is a prefix of more than one session ({listed}); pass the full ID"
            ) from None
        if not candidates:
            raise
        return candidates[0].resolve()
    if not _is_sim_session(found):
        raise RunDirNotFound(f"{found} is not a simulation session: it holds no report.json and no aut_*.json store")
    return found
