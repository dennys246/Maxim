"""Maxim — bio-inspired cognitive architecture.

Public API (verb-based):

    import maxim

    maxim.configure(verbosity=2)
    maxim.run(model="mistral-7b")
    maxim.imagine(goal="test safety")
    maxim.connect("simulated")
    maxim.diagnose()
    maxim.observe("memory")
    maxim.introspect("causal")   # alias for observe
"""

__version__ = "1.3.7"


def _self_engage_offline() -> None:
    """Latch a process started with ``MAXIM_OFFLINE`` truthy from its first ``import maxim`` (#1315 §6
    "Self-engage in children": spawn-mode multiprocessing children and sub-sims). Stdlib-only and cheap: the leaf
    ``maxim._offline`` is imported only when the variable is set, so an ordinary import carries no audit hook."""
    import os

    raw = os.environ.get("MAXIM_OFFLINE")
    if not raw:
        return
    from maxim import _offline

    if _offline.truthy(raw):
        _offline.engage("MAXIM_OFFLINE set at import maxim")


_self_engage_offline()

# Verb-based public API — lazy-loaded to keep ``import maxim`` fast.
_API_VERBS = frozenset(
    {
        "configure",
        "connect",
        "diagnose",
        "imagine",
        "introspect",
        "observe",
        "recall",
        "run",
        # Phase 8 additions:
        "campaign",
        "benchmark",
        "research",
        "on",
        "register_tool",
        "unregister_tool",
        "list_registered_tools",
        "clear_registered_tools",
        "register_persona",
        "tool",
        "list_models",
        "download_model",
        "delete_model",
        # (get_session/list_sessions removed — use maxim.load.session/sessions)
    }
)

# Sub-module namespaces — lazy-loaded as ``maxim.create``, ``maxim.load``.
_API_SUBMODULES = {
    "create": "maxim.create",
    "devices": "maxim.devices",  # #1806 §3b: a namespace, not a verb (the README verb count does not change)
    "load": "maxim.load",
}

# Also expose key types for library users who need them directly.
_API_TYPES = {
    "DiagnosticReport": "maxim.api",
    "CampaignResult": "maxim.api",
    "BenchmarkResult": "maxim.api",
    "ResearchResult": "maxim.api",
    "EventHandle": "maxim.api",
    "ModelInfo": "maxim.api",
    # Event payload types (for on() callbacks)
    "ToolCallEvent": "maxim.api",
    "MemoryCaptureEvent": "maxim.api",
    "PainSignalEvent": "maxim.api",
    "PromptEvent": "maxim.api",
    # Error hierarchy — category-level exceptions users can catch
    "MaximError": "maxim.exceptions",
    "ConfigurationError": "maxim.exceptions",
    "MaximConnectionError": "maxim.exceptions",
    "ModelError": "maxim.exceptions",
    "ModelLoadError": "maxim.exceptions",
    "ToolExecutionError": "maxim.exceptions",
    "ToolNotFoundError": "maxim.exceptions",
    "MaximMemoryError": "maxim.exceptions",
    # Leaf, exported because a stable verb names it: load.agent() documents
    # MemoryCorruptionError as its raise type (review fold).
    "MemoryCorruptionError": "maxim.exceptions",
    # Leaf, exported because stable methods raise it: a store's save() over a file it never read (#939).
    "StoreOverwriteRefused": "maxim.exceptions",
    # Leaf, exported because a stable verb raises it: load.session() on an ambiguous ID or prefix (#932).
    "RunDirAmbiguous": "maxim.exceptions",
    # Leaf, exported because a stable verb raises it: imagine(resume=) on a session that does not exist (#932).
    "RunDirNotFound": "maxim.exceptions",
    # Leaf, exported because a stable verb raises it: imagine(resume=) whose saved memory does not load (#2066).
    "ResumeStoreUnloadable": "maxim.exceptions",
    "PlanningError": "maxim.exceptions",
    "HardwareError": "maxim.exceptions",
    "MaximRuntimeError": "maxim.exceptions",
    # Return types from API verbs
    "RobotController": "maxim.hardware.controller",
    # SEM types — stable public types for embodiment composition
    "Entity": "maxim.embodiment.sem",
    # Session + Report types
    "Session": "maxim.session",
    "Report": "maxim.report",
}

__all__ = [
    "__version__",
    "get_version_info",
    # Original verbs
    "configure",
    "connect",
    "diagnose",
    "imagine",
    "introspect",
    "observe",
    "recall",
    "run",
    # Phase 8 verbs
    "campaign",
    "benchmark",
    "research",
    "on",
    "register_tool",
    "unregister_tool",
    "list_registered_tools",
    "clear_registered_tools",
    "register_persona",
    "tool",
    "list_models",
    "download_model",
    "delete_model",
    # Types
    "DiagnosticReport",
    "CampaignResult",
    "BenchmarkResult",
    "ResearchResult",
    "EventHandle",
    "ModelInfo",
    # Event payload types
    "ToolCallEvent",
    "MemoryCaptureEvent",
    "PainSignalEvent",
    "PromptEvent",
    "Session",
    "Report",
    # SEM types (Entity is constructable; Sensor/Modulator are Protocols — import from maxim.embodiment.sem)
    "Entity",
    # Errors (category-level)
    "MaximError",
    "ConfigurationError",
    "MaximConnectionError",
    "ModelError",
    "ModelLoadError",
    "ToolExecutionError",
    "ToolNotFoundError",
    "MaximMemoryError",
    "MemoryCorruptionError",
    "StoreOverwriteRefused",
    "RunDirAmbiguous",
    "RunDirNotFound",
    "ResumeStoreUnloadable",
    "PlanningError",
    "HardwareError",
    "MaximRuntimeError",
    # Return types
    "RobotController",
    # Sub-module namespaces
    "create",
    "devices",
    "load",
]


def _has_git_metadata(repo_root: str) -> bool:
    """Return True if ``repo_root`` looks like a git repo.

    Recognizes BOTH shapes:

    - Regular checkout: ``<repo_root>/.git`` is a directory.
    - Git worktree: ``<repo_root>/.git`` is a FILE containing a
      ``gitdir:`` pointer to the main checkout's gitdir.

    Returns False for PyPI installs (no ``.git`` at all). The CLAUDE.md
    "parallel sessions use worktrees" pattern needs both shapes
    recognized; the pre-refactor ``os.path.isdir`` guard dropped
    ``git_hash`` + ``git_message`` from ``get_version_info()`` whenever
    the function was called from a worktree, breaking
    ``test_includes_git_hash`` in any worktree-hosted fast-suite run.
    """
    import os

    return os.path.exists(os.path.join(repo_root, ".git"))


def get_version_info() -> dict[str, str]:
    """Return version + git hash for debug/version endpoint."""
    import os

    info: dict[str, str] = {"version": __version__}

    from maxim._offline import is_offline

    if is_offline():
        return info  # every git spawn is refused offline (#1315 §1A.7): no stamp, and nothing swallowed

    # Guard: only shell out to git if we're in a repo (PyPI installs won't
    # have .git). See ``_has_git_metadata`` for the dir/file shape handling.
    _pkg_dir = os.path.dirname(os.path.abspath(__file__))
    _repo_root = os.path.dirname(os.path.dirname(_pkg_dir))  # src/maxim -> src -> repo
    if not _has_git_metadata(_repo_root):
        return info

    import subprocess

    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=3,
            cwd=_repo_root,
        )
        if result.returncode == 0:
            info["git_hash"] = result.stdout.strip()
    except Exception:
        pass
    try:
        result = subprocess.run(
            ["git", "log", "-1", "--format=%s"],
            capture_output=True,
            text=True,
            timeout=3,
            cwd=_repo_root,
        )
        if result.returncode == 0:
            info["git_message"] = result.stdout.strip()
    except Exception:
        pass
    return info


def __dir__():
    """Expose all public names for tab-completion and dir()."""
    return sorted(set(__all__) | set(globals().keys()))


def __getattr__(name: str):
    """Lazy-load API verbs, types, and sub-modules on first access."""
    if name in _API_VERBS:
        from maxim import api

        func = getattr(api, name)
        globals()[name] = func  # Cache for subsequent calls
        return func
    if name in _API_SUBMODULES:
        import importlib

        mod = importlib.import_module(_API_SUBMODULES[name])
        globals()[name] = mod
        return mod
    if name in _API_TYPES:
        import importlib

        mod = importlib.import_module(_API_TYPES[name])
        obj = getattr(mod, name)
        globals()[name] = obj
        return obj
    raise AttributeError(f"module 'maxim' has no attribute {name!r}")
