"""``store_digest`` for scripts, loaded from THIS repo's ``src/maxim/utils/store_digest.py`` by path (#1944 PR B).

A harness that copies a data home for a resume, and checks the copy against the run's stamped digests, must not import
the ``maxim`` package it is measuring. So this loads the one source file by its path, never through ``sys.path``, and
re-exports it, the same way ``scripts/_child_env.py`` does. That module is stdlib only. One definition serves
``src/`` and ``scripts/``.

Its caller is the gates line's B4 harness (``scripts/benchmark_cross_session.py::copy_home_for_resume``, which lands in
that line's own PR): it digests its full copy of a home with :func:`stores_digest` and checks it against the prior
run's stamped end digest. Until that lands, only tests import it.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

_SOURCE = Path(__file__).resolve().parent.parent / "src" / "maxim" / "utils" / "store_digest.py"
_spec = importlib.util.spec_from_file_location("_maxim_store_digest_by_path", _SOURCE)
if _spec is None or _spec.loader is None:  # pragma: no cover - the file ships with the repo
    raise ImportError(f"cannot load {_SOURCE}")
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)

STORES_DIGEST_EXCLUDES = _module.STORES_DIGEST_EXCLUDES
excluded = _module.excluded
stores_entries = _module.stores_entries
digest_entries = _module.digest_entries
stores_digest = _module.stores_digest

__all__ = ["STORES_DIGEST_EXCLUDES", "digest_entries", "excluded", "stores_digest", "stores_entries"]
