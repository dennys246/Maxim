"""Global deterministic seeding for reproducible simulation runs.

S4 of simulator_upgrades_plan. Provides a single entry point to seed
all RNG sources (stdlib random, numpy, torch, PYTHONHASHSEED) from one
integer seed. Also provides per-agent RNG derivation to prevent
cross-agent decision correlation in multi-agent sims.

Usage:
    from maxim.utils.seeding import seed_all, make_agent_rng

    seed_all(42)  # Call once at startup before heavy imports
    rng = make_agent_rng(42, "agent_0")  # Per-agent RNG
"""

from __future__ import annotations

import hashlib
import logging
import os
import random
import threading
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

logger = logging.getLogger(__name__)

# Module-level flag to track whether seeding has been applied
_global_seed: int | None = None
# #1305: how many owned generators each owner key has built since the last seed_all (owned_rng).
_owned_counts: dict[str, int] = {}
_owned_lock = threading.Lock()


def seed_all(seed: int) -> None:
    """Seed all RNG sources for deterministic execution.

    Should be called as early as possible in the process — before any
    imports that construct RNG state (numpy, torch, etc.).

    Sets:
        - os.environ["PYTHONHASHSEED"] (must be set before interpreter start
          for full effect, but we set it anyway for subprocess propagation)
        - random.seed()
        - numpy.random.seed() (if numpy is importable)
        - torch.manual_seed() + torch.cuda.manual_seed_all() (if torch is importable)
        - the seed :func:`owned_rng` / :func:`owned_np_rng` derive from, and their per-owner counts back to 0
    """
    global _global_seed
    with _owned_lock:
        _global_seed = seed
        _owned_counts.clear()

    # PYTHONHASHSEED — set for subprocess propagation. Note: changing this
    # after interpreter start doesn't affect the current process's hash()
    # behavior, but child processes (like S3's persistence_child) will pick
    # it up.
    os.environ["PYTHONHASHSEED"] = str(seed)

    # stdlib random
    random.seed(seed)

    # numpy
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass

    # torch (optional — only installed with llm-torch extra)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass

    logger.info("Global seed set: %d", seed)


def get_global_seed() -> int | None:
    """Return the global seed if set, else None."""
    return _global_seed


def make_agent_rng(base_seed: int, agent_id: str) -> random.Random:
    """Create a per-agent RNG stream derived from base seed + agent_id.

    Each agent gets a deterministic but uncorrelated RNG stream. This
    prevents cross-agent decision correlation that would look like
    information leak even without any shared state.

    The derivation uses SHA-256 to mix seed + agent_id into a new seed,
    avoiding simple seed+offset patterns that can produce correlated
    subsequences in linear congruential generators.

    Args:
        base_seed: The global seed from --seed.
        agent_id: Unique agent identifier (e.g., "agent_0", "npc_bartender").

    Returns:
        A random.Random instance seeded deterministically from the inputs.
    """
    derived_seed = _derive_seed(base_seed, agent_id)
    rng = random.Random(derived_seed)
    logger.debug("Agent RNG: agent_id=%s derived_seed=%d", agent_id, derived_seed)
    return rng


def _derive_seed(base_seed: int, key: str) -> int:
    """Mix seed and key via SHA-256 for an uncorrelated derivation (first 64 bits)."""
    h = hashlib.sha256(f"{base_seed}:{key}".encode()).hexdigest()
    return int(h[:16], 16)


def _owned_seed(owner: str) -> int | None:
    """The seed of the next generator ``owner`` builds: derived from the seed seed_all last set, the owner key and
    how many generators that key has built since then (so two instances of one class draw different streams).
    None when no seed was set: the run is unseeded."""
    with _owned_lock:
        n = _owned_counts.get(owner, 0)
        _owned_counts[owner] = n + 1
        base = _global_seed
    return None if base is None else _derive_seed(base, f"owned:{owner}#{n}")


def owned_rng(owner: str) -> random.Random:
    """A stdlib generator owned by one object (#1305), never the process-global ``random`` stream.

    After ``seed_all(s)``, objects built in the same order get the same streams, whatever else draws from the
    global streams meanwhile, and a draw from one never advances them. ``owner`` names the owning class (a stable
    string, e.g. ``"attention.AttentionNetwork"``). Unseeded runs get an unseeded generator.
    """
    return random.Random(_owned_seed(owner))


def owned_np_rng(owner: str) -> np.random.Generator:
    """The numpy counterpart of :func:`owned_rng`: a ``numpy.random.Generator``, never the legacy global
    ``np.random`` stream."""
    import numpy as np

    return np.random.default_rng(_owned_seed(owner))


def stable_hash_32(text: str) -> int:
    """Deterministic unsigned 32-bit hash of a string (process-independent).

    Replacement for ``hash(s) & 0xFFFFFFFF`` at every site whose value
    crosses a persistence boundary.  Python's builtin ``hash()`` for str
    is randomized per process (PYTHONHASHSEED), so persisted values can
    never match values recomputed after a restart — the bug class that
    silently broke ``SituationSignature`` matching and ``SimilarityIndex``
    recall across sessions (see tests/unit/test_stable_hash_two_process.py).

    Uses SHA-256, same pattern as
    ``memory/hippocampus_consolidation.py::_context_signature``. Encodes with ``surrogatepass`` so a lone surrogate
    (text decoded with ``surrogateescape``: undecodable file names, subprocess output) hashes instead of raising; no
    string that encodes strictly changes its hash (#1751).
    """
    return int.from_bytes(hashlib.sha256(text.encode("utf-8", "surrogatepass")).digest()[:4], "big")


def stable_hash_64_signed(text: str) -> int:
    """Deterministic SIGNED 64-bit hash of a string (process-independent).

    For call sites that sum hash values and branch on the SIGN of the sum
    (``SemanticLSH.hash`` / ``NeuralSemanticLSH._fallback_hash`` hyperplane
    bits).  An unsigned digest would make every sum positive and collapse
    all hash bits to 1 — the signed range keeps the bit distribution
    balanced, matching the builtin ``hash()`` semantics it replaces. Encodes with ``surrogatepass``, as
    ``stable_hash_32`` does (#1751).
    """
    return int.from_bytes(hashlib.sha256(text.encode("utf-8", "surrogatepass")).digest()[:8], "big", signed=True)
