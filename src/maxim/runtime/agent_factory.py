"""Agent Factory — creates independent agent instances with isolated subsystems.

Each agent created by the factory gets its own:
- Hippocampus (separate episodic memory persistence)
- NAc (separate causal learning)
- ATL (separate semantic concepts)
- MemoryHub (independent coordinator)
- ToolRegistry (empty until the runtime registers tools)
- Executor (isolated tool execution, gated by ``AgentConfig.policy``)

The factory does NOT create the full agent loop infrastructure
(LoopController, ContextPool, etc.) — that's run_agentic_loop()'s job.
Instead, it creates the subsystems that the loop needs, suitable for
both full PC agents (via run_agentic_loop) and lightweight NPC agents
(via AgentPool.run_turn).

Example::

    factory = AgentFactory()
    guard = factory.create_npc_agent(
        npc_name="captain_aldric",
        entity_ref="npcs/guard",
        personality="A stern guard, loyal to the crown.",
    )
    # guard.hippocampus, guard.nac, guard.tool_registry are all independent
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from maxim.runtime.config_loader import resolve_hippocampus_memory_kwargs, resolve_memory_strategy
from maxim.decisions.nac import require_agent_id

from maxim.runtime.tool_policy import ToolPolicy

from maxim.exceptions import AgentConfigContradiction, StoreOverwriteRefused
from maxim.integration.session_ownership import ENDING_WAIT_CAP_S, SessionTicket
from maxim.utils.deadline import Deadline

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class AgentConfig:
    """Configuration for spawning an independent agent instance."""

    agent_id: str
    role: str = "npc"  # "pc", "npc", "companion"
    entity_spec: str | None = None  # Component ref for SEM body
    persistence_dir: str | None = None  # Auto-generated if None
    model_profile: str | None = None  # LLM profile override (NPCs use cheaper models)
    # What the executor may dispatch (#1315 item 3, V3), passed to ``build_executor(policy=)`` by
    # ``create_full_agent``. REQUIRED and keyword-only (every other field has a default): ``AgentConfig(...)``
    # without it is a TypeError. ``None`` means only "no executor is built" (``create_npc_agent``); it is never
    # translated into a policy, and ``create_full_agent(with_executor=True)`` refuses it. Replaces the
    # ``permissions`` field (§1A.5), which ``None`` made an allow-all.
    policy: ToolPolicy | None = field(kw_only=True)
    personality: str | None = None  # System prompt overlay
    remembers: bool = True  # Enable hippocampus
    learns: bool = True  # Enable NAc
    # with_bio_stack=True builds BOTH (build_bio_stack has no flag for either), so turning one off beside it is
    # refused in __post_init__ (AgentConfigContradiction, #1225) rather than undone by create_full_agent.

    # F2: Full agent construction config (used by create_full_agent)
    with_bio_stack: bool = False  # Construct BioStack (pain_bus + reaction_bus etc.)
    with_executor: bool = False  # Construct Executor via build_executor
    with_pain_bridge: bool = True  # Subscribe ToolPainBridge to PainBus for out-of-band pain.
    # NOTE: bridge CONSTRUCTION is always gated on nac (not pain_bus).
    # with_pain_bridge only controls SUBSCRIPTION. When True + with_bio_stack=True,
    # both the bridge and create_pain_nac_subscriber are subscribed to the same
    # PainBus — correctness is load-bearing on the context-similarity mismatch
    # (see pain_bus_bridge_subscriber_unification.md). Set False when the agent's
    # tools don't produce SEM embodiment pain (e.g., orchestrator sim tools).
    with_fear_gate: bool = False  # Wrap executor with FearGatedExecutor
    embodiment_ref: str | None = None  # SEM component ref for embodiment (non-sim only)

    # Cross-session persistence (nac_cross_session_persistence.md): whether
    # build_bio_stack RESTORES persisted state (hippocampus/NAc/EC/cerebellum)
    # from persistence_dir at construction. Default True — a persistent agent
    # home is expected to remember. Set False for agents that must start each
    # run fresh while keeping their writes (the sim orchestrator NPC: its
    # ~/.maxim/orchestrator home accumulates state for the future "Phase 3"
    # cross-session-orchestration work, but reading months of unaudited
    # accumulation into every sim run would make the narrator/orchestrator a
    # cross-run confound — the narrator-state-confound class. Review fold,
    # Arch #2.) NOTE: this is deliberately separate from create_agent's
    # ``auto_load`` parameter, which governs only the skeleton subsystems
    # that create_full_agent discards when with_bio_stack=True.
    load_persisted: bool = True

    # D17: what to do when a persisted subsystem file is unreadable.
    #   "warn"  — log a WARNING and continue with fresh state (DEFAULT). An unreadable
    #             hippocampus/atl file (data errors only; an OSError is not) is first
    #             copied to <name>.corrupt-<UTC> (#939).
    #   "raise" — abort with MemoryCorruptionError naming every corrupt file.
    # Typed + validated in __post_init__ (review fold, cross-confirmed): a bare
    # str compared with `== "raise"` means "Raise"/"fail"/"" silently degrade to
    # lenient — a silent no-op on a SAFETY switch, in a change whose whole thesis
    # is that silent failures are the defect. Forgetting is now a ValueError.
    # The default is deliberately NOT "raise": SCN/hippocampus restore runs
    # inside this canonical builder for EVERY caller, so raising by default
    # would change behaviour far outside the stable load path (the
    # shared-builder activation rule). ``maxim.load.agent()`` — an API named
    # `load`, whose contract is to restore or fail — opts in to "raise".
    # Either way the failure is now LOUD; it used to be `except: pass`.
    on_corrupt: Literal["warn", "raise"] = "warn"

    def __post_init__(self) -> None:
        # Refused where the agent is named, before any home is built: NAc refuses a key separator
        # on every credit write, and the reaction path reports that only at DEBUG.
        require_agent_id(self.agent_id, where="AgentConfig.agent_id")
        if self.on_corrupt not in ("warn", "raise"):
            raise ValueError(f"AgentConfig.on_corrupt must be 'warn' or 'raise', got {self.on_corrupt!r}")
        self.refuse_contradictions()

    def refuse_contradictions(self) -> None:
        """Raise ``AgentConfigContradiction`` when ``with_bio_stack=True`` sits beside ``remembers=False`` or
        ``learns=False`` (#1225). Run at construction and again by ``create_full_agent``: the config is mutable, so a
        flag set after construction would otherwise be undone in silence."""
        undone = tuple(name for name in ("remembers", "learns") if self.with_bio_stack and not getattr(self, name))
        if undone:
            raise AgentConfigContradiction(
                f"AgentConfig {self.agent_id!r}: with_bio_stack=True builds a Hippocampus and a NAc, so "
                f"{' and '.join(f'{n}=False' for n in undone)} cannot be honoured beside it (#1225). Drop "
                "with_bio_stack for a lightweight agent, or keep both flags True.",
                fields=undone,
            )


# ---------------------------------------------------------------------------
# D17 — corrupt persisted state is reported, never silently replaced
# ---------------------------------------------------------------------------


def _note_corruption(
    corrupt: list[dict[str, str]] | None,
    subsystem: str,
    path: "Path",
    error: object,
) -> None:
    """Record one unreadable persistence file and log it loudly.

    Fresh state still replaces the corrupt file in memory so construction can
    finish, but the caller now learns that it happened. Whether that becomes a
    hard failure is the caller's choice via ``AgentConfig.on_corrupt``.
    """
    detail = str(error) if not isinstance(error, Exception) else f"{type(error).__name__}: {error}"
    log.warning("Corrupt %s state at %s (%s) — continuing with fresh %s", subsystem, path, detail, subsystem)
    if corrupt is not None:
        # Whether the file is UNREADABLE (a data error) rather than unreachable (OSError): only the
        # former may be copied aside and replaced by a fresh store (#939).
        from maxim.memory.store import is_unreadable_store_error

        unreadable = isinstance(error, BaseException) and is_unreadable_store_error(error)
        corrupt.append(
            {"subsystem": subsystem, "path": str(path), "error": detail, "unreadable": "yes" if unreadable else ""}
        )


def reset_nac_beside_unreadable_ec(nac: Any, *, ec: Any) -> None:
    """Start the NAc fresh because its EC could not be read (#971, owner decision 2026-09-28).

    NAc's reward and cluster biases key on EC node ids, so a readable ``nac.json`` restored beside an EC
    that started empty points at nodes that no longer exist -- the dangling state the NAc/EC pair
    invariant exists to prevent. Its file is kept as ``nac.json.corrupt-<UTC>`` like an unreadable one,
    then the NAc saves fresh in its place. If that copy cannot be made, the NAc is emptied anyway but
    stops owning its file, so a save over it is refused and the readable file stays the only copy.
    The reverse needs nothing: EC nodes without biases dangle nothing. When the NAc's copy fails, the EC
    also stops owning ``ec.json``: the pair on disk then stays exactly as it was, rather than a fresh
    ``ec.json`` beside the old biases.
    """
    if nac is None:
        return
    if not getattr(getattr(nac, "config", None), "persistence_path", None):
        return  # a pathless NAc loaded nothing from a home
    copy = nac.start_fresh_keeping_copy(
        reason="is readable, but its EC (ec.json) was not, and its biases key on EC node ids"
    )
    if copy is None and nac.may_write() is False and ec is not None:
        # The NAc could not keep its copy, so nac.json stays as it is on disk; if the EC saved fresh over
        # ec.json, the next run would restore exactly the dangling pair this exists to prevent. Keep the
        # pair together: the EC does not save over its file either.
        ec.disown_store_file()
        log.error("The EC will not save over its file either, so the NAc/EC pair on disk stays consistent")


def check_nac_ec_pairing(agent_dir: "Path") -> str | None:
    """Report a half-present NAc/EC pair on disk.

    D2's invariant is that these two are inseparable: NAc's reward biases are
    keyed by EC node ids, so restoring one without the other yields biases
    pointing at nodes the other side will never re-allocate. The CLI guard
    (``cli_utils.MEMORY_PAIRS``) stops an operator CLEARING half the pair; this
    catches the state that actually reaches a loader — a manual ``rm``, an
    interrupted write, or a restore from a partial backup (review fold,
    cross-confirmed by both lenses).

    WARNS, never raises, and deliberately does NOT count as corruption for
    ``on_corrupt="raise"``. A half-present pair is not an unreadable file: every
    agent persisted before EC restore existed on this path has ``nac.json`` and
    no ``ec.json``, so treating it as corruption would refuse to load every
    pre-existing agent. The biases in those files already dangle — that is a
    property of the saved data, not a reason to make the agent unloadable — and
    the fix is to re-save, which requires loading first.

    Returns the warning text if the pair is half-present, else None.
    """
    nac_p, ec_p = agent_dir / "nac.json", agent_dir / "ec.json"
    have_nac, have_ec = nac_p.exists(), ec_p.exists()
    if have_nac == have_ec:
        return None
    present, missing = (nac_p, ec_p) if have_nac else (ec_p, nac_p)
    msg = (
        f"Half-present NAc/EC pair: {present.name} exists but {missing.name} does not. "
        "NAc reward biases are keyed by EC node ids, so restoring one without the "
        "other leaves those biases pointing at nodes that will never be re-allocated."
    )
    log.warning("%s (%s)", msg, agent_dir)
    return msg


# The files an agent's stores persist in its home (factory + bio stack + hub).
AGENT_STATE_FILES = (
    "hippocampus.json",
    "nac.json",
    "ec.json",
    "atl.json",
    "scn.json",
    "angular_gyrus.json",
    "cerebellum.json",
    "memories.json",
    "hippocampus.json.backup",
)


def persisted_agent_state(agent_dir: Path) -> list[Path]:
    """The persisted store files in an agent's home (``AGENT_STATE_FILES``, and anything under its
    ``memory_hub/`` directory). Empty for a missing home or one holding only unrelated files (#939:
    ``maxim.create.agent`` refuses a home that already holds state, instead of writing a fresh agent
    over part of it)."""
    if not agent_dir.is_dir():
        return []
    found = [agent_dir / name for name in AGENT_STATE_FILES if (agent_dir / name).is_file()]
    hub_dir = agent_dir / "memory_hub"
    if hub_dir.is_dir():
        found += sorted(p for p in hub_dir.rglob("*") if p.is_file())
    return found


def migrate_agent_state(legacy_dir: Path, agent_dir: Path) -> bool:
    """Move an agent's store files from ``legacy_dir`` into ``agent_dir`` -- whole, or not at all (#932).

    Built for ``maxim.run``'s agent, which lived flat in ``<home>/sessions/`` before 1.3.2. Returns whether
    it migrated. "State" is ``persisted_agent_state`` -- the same definition ``create.agent`` refuses on:

    - ``legacy_dir`` holds none: nothing to do.
    - ``agent_dir`` already holds some: that agent is the real one. The legacy files stay where they are
      and a warning names them; nothing is merged.
    - Otherwise the files are copied into a uniquely named staging directory beside ``agent_dir``, and
      ``atomic_io.atomic_install_dir`` fsyncs it and renames it into place in one step. A failure or a
      kill never leaves a partial agent at ``agent_dir`` for the next run to load as whole, and the
      originals are deleted only after the rename. Anything ``agent_dir`` held that is not state (a
      ``.DS_Store``, an empty ``memory_hub/``, a ``<store>.corrupt-<UTC>`` copy) is carried into the new
      directory, because the rename needs an empty target; a kill in that window leaves it in the
      ``.<name>.migrating-*`` staging directory, which is not an agent and is never deleted for you.
    - Another process that installs the agent first wins: this one discards its copy and returns False.
    - An entry in ``agent_dir`` whose name the new agent needs and that holds a file raises
      ``FileExistsError`` naming it, before anything is touched.
    - If a carried entry cannot be put back after a failure, the staging directory is kept as its only
      copy, and a warning names it.

    Files outside ``AGENT_STATE_FILES`` and ``memory_hub/`` -- for example ``<store>.corrupt-<UTC>``
    copies -- stay in ``legacy_dir``. Any other failure propagates with the legacy agent untouched.
    """
    import shutil
    import tempfile

    from maxim.utils.atomic_io import atomic_install_dir

    legacy_files = persisted_agent_state(legacy_dir)
    if not legacy_files:
        return False
    if persisted_agent_state(agent_dir):
        log.warning(
            "Not migrating the agent state in %s: %s already holds an agent. Left in place "
            "(delete them once you no longer need them): %s",
            legacy_dir,
            agent_dir,
            ", ".join(str(p) for p in legacy_files),
        )
        return False
    agent_dir.parent.mkdir(parents=True, exist_ok=True)
    residue_entries = sorted(agent_dir.iterdir()) if agent_dir.is_dir() else []
    staged_names = {src.relative_to(legacy_dir).parts[0] for src in legacy_files}
    for entry in residue_entries:
        # A name the stage will hold cannot be carried. Only memory_hub/ can collide with no state in it, so
        # it holds no files; anything else colliding is refused before anything is touched.
        if entry.name in staged_names and not _holds_no_files(entry):
            raise FileExistsError(f"cannot migrate into {agent_dir}: {entry} is in the way (move it aside)")
    stage = Path(tempfile.mkdtemp(prefix=f".{agent_dir.name}.migrating-", dir=agent_dir.parent))
    # mkdtemp makes it 0700 and the rename keeps that; give the agent home the mode its siblings get.
    try:
        stage.chmod(agent_dir.parent.stat().st_mode & 0o777)
    except OSError as exc:  # a mount that rejects chmod: the agent home stays owner-only
        log.debug("Could not set the mode of %s: %s", stage, exc)
    residue: list[str] = []
    try:
        for src in legacy_files:
            dst = stage / src.relative_to(legacy_dir)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        for entry in residue_entries:
            if entry.name in staged_names:  # file-free (checked above): nothing to carry
                _remove_empty_tree(entry)
                continue
            target = stage / entry.name
            if entry.is_dir() and not entry.is_symlink():
                shutil.copytree(entry, target, symlinks=True)
            else:
                shutil.copy2(entry, target, follow_symlinks=False)
            residue.append(entry.name)  # copied: from here the stage holds it, whatever the removal does
            entry.unlink() if entry.is_symlink() or not entry.is_dir() else shutil.rmtree(entry)
        atomic_install_dir(str(stage), str(agent_dir))
    except BaseException as exc:
        if not stage.exists():
            # The rename happened: the agent is installed; only the tail was interrupted.
            log.warning(
                "Migrated the agent state in %s to %s, but was interrupted before removing the originals.",
                legacy_dir,
                agent_dir,
            )
            raise
        if _restore_residue(stage, agent_dir, residue):
            shutil.rmtree(stage, ignore_errors=True)
        else:
            log.warning("Kept %s: it holds files that could not be put back into %s.", stage, agent_dir)
        if isinstance(exc, OSError) and persisted_agent_state(agent_dir):
            # Our stage never got in, so this state is another process's install.
            log.info("Agent state in %s was installed at %s by another process first.", legacy_dir, agent_dir)
            return False
        raise
    log.warning("Migrated the agent state in %s to %s (one time).", legacy_dir, agent_dir)
    for src in legacy_files:
        try:
            src.unlink()
        except OSError as exc:
            log.warning("Migrated %s but could not remove the original: %s", src, exc)
    hub = legacy_dir / "memory_hub"
    if hub.is_dir():
        for d in sorted((p for p in hub.rglob("*") if p.is_dir()), reverse=True) + [hub]:
            try:
                d.rmdir()
            except OSError as exc:
                log.debug("Left %s in place (not empty): %s", d, exc)
    return True


def _holds_no_files(entry: Path) -> bool:
    """A symlink, or a directory tree with no file (or link) anywhere in it."""
    if entry.is_symlink():
        return True
    return entry.is_dir() and not any(p.is_file() or p.is_symlink() for p in entry.rglob("*"))


def _remove_empty_tree(entry: Path) -> None:
    """Remove a symlink (only the link) or a directory tree of empty directories -- never a file.

    ``rmdir`` refuses a directory that still holds anything, so if a file appeared since the check (another
    process's install) this raises instead of deleting it.
    """
    if entry.is_symlink():
        entry.unlink()
        return
    for d in sorted((p for p in entry.rglob("*") if p.is_dir() and not p.is_symlink()), reverse=True):
        d.rmdir()
    entry.rmdir()


def _restore_residue(stage: Path, agent_dir: Path, names: list[str]) -> bool:
    """Merge the entries ``migrate_agent_state`` carried out of ``agent_dir`` back into it.

    Merging, not skipping: a removal that failed partway leaves part of an entry behind, and the stage
    holds the only complete copy. Returns False if anything could not be put back -- the caller then
    keeps the stage.
    """
    import shutil

    ok = True
    for name in names:
        src, dst = stage / name, agent_dir / name
        try:
            agent_dir.mkdir(parents=True, exist_ok=True)
            if src.is_dir() and not src.is_symlink():
                shutil.copytree(src, dst, symlinks=True, dirs_exist_ok=True)
            elif not (dst.exists() or dst.is_symlink()):
                shutil.copy2(src, dst, follow_symlinks=False)
        except OSError as exc:
            ok = False
            log.warning("Could not put %s back into %s: %s", name, agent_dir, exc)
    return ok


def _corruption_error(agent_id: str, corrupt: list[dict[str, str]]) -> Exception:
    """Build the actionable MemoryCorruptionError for ``on_corrupt="raise"``."""
    from maxim.exceptions import MemoryCorruptionError

    lines = [f"  - {c['subsystem']}: {c['path']} ({c['error']})" for c in corrupt]
    plural = "problem" if len(corrupt) == 1 else "problems"
    message = (
        f"Agent '{agent_id}' has {len(corrupt)} persistence {plural} and could not be "
        f"fully restored; refusing to silently substitute fresh state:\n" + "\n".join(lines) + "\n"
        "Recover by repairing or moving the listed file(s), or call "
        'load.agent(..., on_corrupt="fresh") to start those subsystems empty '
        "(an unreadable hippocampus/atl file is first copied to <name>.corrupt-<timestamp>)."
    )
    return MemoryCorruptionError(
        message,
        context={"agent_id": agent_id, "corrupt": corrupt},
    )


# ---------------------------------------------------------------------------
# Agent Instance
# ---------------------------------------------------------------------------


def _maybe_wire_body_state(instance: "AgentInstance") -> None:
    """Exp 44 opt-in body_state wiring (arms B/C of the pre-registered
    ablation, docs/plans/deferred/acting_coach_body_state_ablation.md).

    Default OFF preserves the auto-sense status quo (arm A / all current
    behavior). When ``MAXIM_ENABLE_BODY_STATE_PROMPT`` is truthy AND the
    instance has both an embodiment and a memory hub, route the executor's
    Embodiment into ``MemoryHub.embodiment`` so memory_agent's
    ``format_body_state_for_prompt`` populates ``StructuredContext.
    body_state``. This closes the silent gap the 2026-07-14 deep-dive found
    (hub.embodiment was never wired at any production call site) — but only
    behind the experiment flag until the ablation earns a default.
    """
    if instance.embodiment is None or instance.memory_hub is None:
        return
    from maxim.integration.memory_hub import body_state_prompt_enabled

    if body_state_prompt_enabled():
        instance.memory_hub.embodiment = instance.embodiment


@dataclass
class AgentInstance:
    """A fully independent agent with its own subsystems.

    This is the runtime representation of one agent in a multi-agent
    simulation.  Each instance has isolated memory, tools, and state.
    """

    agent_id: str
    role: str
    config: AgentConfig

    # Memory subsystems (all per-agent, separate persistence)
    hippocampus: Any | None = None
    nac: Any | None = None
    atl: Any | None = None
    memory_hub: Any | None = None

    # Bio-pipeline (F2: populated by create_full_agent)
    bio_stack: Any | None = None  # BioStack from build_bio_stack
    pain_bus: Any | None = None  # PainBus (shortcut to bio_stack.pain_bus)

    # Execution
    tool_registry: Any | None = None
    executor: Any | None = None

    # Embodiment
    entity: Any | None = None
    embodiment: Any | None = None  # Embodiment wrapper (from build_executor)

    # Personality (injected into LLM system prompt)
    personality: str | None = None

    # Internal state
    _memories_exported: bool = field(default=False, repr=False)
    # The ticket start_session() claimed (#1438 PR 0): shutdown() ends the session only while it is still current.
    _session_ticket: Any | None = field(default=None, repr=False)

    def export_memories(self) -> dict[str, Any]:
        """Export agent's memory state for post-sim analysis.

        Reads the Hippocampus through its public surface (``len`` / iteration). It used to read a
        ``.memories`` attribute that does not exist, and an ``except Exception`` turned that error into
        a count of 0 -- so every export reported zero memories beside a store that held some. A failure
        here now raises: a count that cannot be read is not 0.
        """
        result: dict[str, Any] = {"agent_id": self.agent_id, "role": self.role}

        if self.hippocampus is not None:
            from maxim.memory.types import outcome_label, record_success

            memories = list(self.hippocampus)
            result["episodic_memories"] = len(memories)
            result["memory_summaries"] = [
                {
                    "id": str(getattr(m, "id", "?")),
                    # Both record kinds answer ``tool_name`` (#995). No per-episode valence is stored:
                    # ``valence`` read Outcome.valence, which does not exist, so it was always 0 (#993).
                    "tool": m.tool_name or "",
                    "outcome": outcome_label(record_success(m)),
                }
                for m in memories[-20:]  # the 20 newest (the store iterates oldest first)
            ]

        if self.nac is not None:
            stats = self.nac.stats()
            result["causal_links"] = stats.get("total_links", 0)
            result["total_observations"] = stats.get("total_observations", 0)

        return result

    def start_session(self) -> dict[str, int]:
        """Open the memory session this instance's ``shutdown()`` will close.

        The opener and the closer must be the SAME object, on the SAME hub
        (bugs ledger D41 / score card N2): ``shutdown()`` ends the session with
        the ticket this call claimed, and a hub on which no session was ever
        opened consolidates nothing, so an instance whose session was never opened
        persists only ``hippocampus.json`` + ``nac.json`` and silently drops EC,
        SCN, ATL and the Angular Gyrus — after which every ``load.agent()``
        warns "Half-present NAc/EC pair" on the runtime's own output.

        It lives on the INSTANCE rather than in the factory because
        ``create_full_agent`` REPLACES ``self.memory_hub`` with the bio-stack's
        hub after construction; opening in the factory's `create_agent` opened
        the throwaway skeleton and left the real hub closed (caught by both
        lenses of the 1.1.1 Cluster D review round, reproduced black-box).
        The instance is the session's OWNER (``owner=self``, #1438 PR 0). Calling it again
        is idempotent (the same ticket). A loop run on this instance's hub takes the session
        over as a new generation without a restore; ``shutdown()`` then waits for that loop's
        end instead of ending a session a running loop holds.
        """
        if self.memory_hub is None:
            return {}
        try:
            self._session_ticket = self.memory_hub.on_session_start(owner=self)
            return dict(self._session_ticket.start_stats)
        except Exception as e:
            log.warning("Agent %s: memory_hub session start failed: %s", self.agent_id, e)
            return {}

    def shutdown(
        self,
        *,
        consolidation: Literal["full", "lightweight"] = "full",
        deadline: Deadline | None = None,
        loop_wait: Deadline | None = None,
    ) -> bool:
        """Flush memories and clean up resources. True once the session end and the after-steps ran here, or were
        handed to a loop whose end was reached within ``loop_wait``; False when that end was not reached (#1438 PR 1b:
        the console's drain clears the process stop request only after a stop that finished).

        Args:
            consolidation: Explicit session-end flavor (HANDLE seam, part b —
                mirrors ``end_bio_session``): ``"full"`` (default) runs the
                blocking sleep/replay consolidation via ``on_session_end``;
                ``"lightweight"`` persists state but skips the replay via
                ``on_session_end_lightweight``. The default keeps every
                existing caller byte-identical, and is the count-silent-
                failures choice: wrongly lightweight loses consolidation
                silently, wrongly full is loud-but-harmless slowness.
            deadline: The bound on this shutdown's own session end (``None``: no bound; consolidation runs in full
                after the saves).
            loop_wait: The bound on the WAIT for a loop that holds the session (default: ``deadline``; neither: the
                60 s cap). The pool bounds only this, so a large agent still consolidates when it stops; the console
                passes its stop budget as ``deadline`` too (#1438 PR 1b).
        """
        if consolidation not in ("full", "lightweight"):
            raise ValueError(f"consolidation must be 'full' or 'lightweight', got {consolidation!r}")
        if self.memory_hub is not None:
            return self._end_or_hand_over(self.memory_hub, consolidation, deadline, loop_wait or deadline)
        # No hub (an agent without a Hippocampus or a NAc, by design since #1522, or a hub whose construction
        # failed): nothing else saves these stores, and there is no EC to pair the NAc with.
        self._save_hippocampus()
        if self.nac is not None:
            try:
                nac_path = getattr(getattr(self.nac, "config", None), "persistence_path", None)
                if nac_path:
                    self.nac.save(nac_path)
            except StoreOverwriteRefused as e:  # (#971): causal model unsaved, file kept
                log.error("Agent %s: NAc not saved: %s", self.agent_id, e)
            except Exception as e:
                log.warning("Agent %s: NAc save failed: %s", self.agent_id, e)
        self._save_cerebellum()
        return True

    def _save_hippocampus(self) -> None:
        if self.hippocampus is None:
            return
        try:
            persist_path = getattr(getattr(self.hippocampus, "config", None), "persistence_path", None)
            if persist_path:
                self.hippocampus.save(persist_path)
        except StoreOverwriteRefused as e:  # (#939): memories unsaved, file kept
            log.error("Agent %s: hippocampus not saved: %s", self.agent_id, e)
        except Exception as e:
            log.warning("Agent %s: hippocampus save failed: %s", self.agent_id, e)

    def _save_cerebellum(self) -> None:
        # Review fix (Arch #2): save cerebellum forward models on shutdown.
        # Without this, learned forward models are lost every session.
        if self.bio_stack is not None:
            try:
                self.bio_stack.save_cerebellum()
            except Exception as e:
                log.warning("Agent %s: cerebellum save failed: %s", self.agent_id, e)

    def _after_session_end(self, hub: Any) -> None:
        """The steps that may run only once the session has ended: the hub's workers stop, the hippocampus is saved if
        anything reached it since the session end saved it (``MemoryHub.hippocampus_unsaved``), the cerebellum is
        saved (the hub's end never saves it)."""
        hub.shutdown()  # the ConceptExtractor thread lives from construction
        if hub.hippocampus_unsaved():
            self._save_hippocampus()
        self._save_cerebellum()

    def _end_or_hand_over(
        self,
        hub: Any,
        consolidation: Literal["full", "lightweight"],
        deadline: Deadline | None,
        loop_wait: Deadline | None,
    ) -> bool:
        """End the session as owner, or hand the after-steps to the loop that took it over (#1438 PR 1a, #1520).
        False when the end this call waited for was not reached (``session_end_not_reached``), or was reached as an
        abandon that dropped the handed-over steps (``session_after_steps_dropped``, #1866 PR 1b); True otherwise,
        including when the hub's end raised (logged): nothing is still running.

        A loop that holds the session runs the after-steps at its own end (``MemoryHub.run_after_session_end_ticket``);
        this call then waits for THAT generation's end within ``loop_wait`` (else a 60 s cap) and returns either way.
        With nothing going to end the session (an OPEN session no loop holds, opened by someone else), it logs
        ``session_end_not_reached`` and runs none of them. A session already running its after-steps (a second
        shutdown) is waited for, then this call runs its own. ``hub`` is ``self.memory_hub``, checked for None.
        """
        wait_s = loop_wait.remaining() if loop_wait is not None else None
        try:
            if hub.holds_session(self._session_ticket):
                if consolidation == "lightweight":
                    hub.on_session_end_lightweight(self._session_ticket, deadline=deadline)
                else:
                    hub.on_session_end(self._session_ticket, deadline=deadline)
            elif (
                handed_to := hub.run_after_session_end_ticket(
                    f"agent-shutdown:{id(self)}", lambda: self._after_session_end(hub)
                )
            ) is not None:
                return self._await_handed_over_end(handed_to, wait_s)
            elif not hub.wait_session_ended(deadline_s=wait_s):  # at once for an OPEN session no loop holds
                log.warning(
                    "Agent %s: session_end_not_reached — the memory session is held by another opener (a harness "
                    "that has not ended it yet, or an end still running past this wait); shutdown skipped its "
                    "after-steps",
                    self.agent_id,
                )
                return False
        except Exception as e:
            log.warning("Agent %s: memory_hub shutdown failed: %s", self.agent_id, e)
        self._after_session_end(hub)
        return True

    def _await_handed_over_end(self, handed_to: SessionTicket, wait_s: float | None) -> bool:
        """Wait for the generation this shutdown handed its after-steps to, and learn whether they ran (#1866 PR 1b,
        S2). False when its end was not reached within ``wait_s`` (else the 60 s cap), or when it was abandoned and
        the steps were dropped; True when it ended and ran them. It waits on THAT generation's ticket, so a later
        open cannot be mistaken for its end."""
        cap = ENDING_WAIT_CAP_S if wait_s is None else max(0.0, min(wait_s, ENDING_WAIT_CAP_S))
        if not handed_to.end_done.wait(cap):
            log.warning(
                "Agent %s: session_end_not_reached — a running loop holds the memory session; its own end "
                "persists it and runs this shutdown's after-steps (hub workers, cerebellum)",
                self.agent_id,
            )
            return False
        if handed_to.after_steps_dropped:
            log.warning(
                "Agent %s: session_after_steps_dropped — the loop holding the memory session was abandoned (its stop "
                "bound expired), so this shutdown's after-steps (hub workers, cerebellum) never ran",
                self.agent_id,
            )
            return False
        return True


def _adopt_bio_stack(instance: AgentInstance, bio: Any) -> None:
    """Swap the bio-stack's handles into ``instance`` and open the memory session on the hub it keeps."""
    instance.hippocampus = bio.hippocampus
    instance.nac = bio.nac
    instance.atl = bio.atl
    instance.memory_hub = bio.memory_hub
    # D41/N2: open on the hub the caller keeps, HERE rather than before the
    # return — steps 3-4 below can roll back via instance.shutdown(), and a
    # rollback that closes an unopened session consolidates nothing while
    # still writing nac.json without ec.json (tripping check_nac_ec_pairing
    # on the next load). A loop run later takes the session over without a restore (#1438 PR 0).
    instance.start_session()


# ---------------------------------------------------------------------------
# Nickname derivation for sim logging
# ---------------------------------------------------------------------------


def _derive_nickname(config: AgentConfig) -> str:
    """Derive a short, thematic display nickname for an agent.

    Priority: entity_spec name > personality first word > agent_id.
    Keeps it <=12 chars for display column alignment.
    """
    # Entity spec: "weapons/rusty_sword" → "Rusty Sword"
    if config.entity_spec:
        # Take the last path component and humanize it
        raw = config.entity_spec.rsplit("/", 1)[-1]
        name = raw.replace("_", " ").replace("-", " ").title()
        return name[:12]

    # Personality: "A grizzled merchant who..." → "Merchant"
    if config.personality:
        # Find the first capitalized or interesting word after common articles
        words = config.personality.split()
        skip = {"a", "an", "the", "is", "was", "are", "very", "quite"}
        for word in words:
            clean = word.strip(".,;:!?\"'")
            if clean.lower() not in skip and len(clean) > 1:
                return clean.capitalize()[:12]

    # NPC agents: "npc_merchant" → "Merchant"
    if config.agent_id.startswith("npc_"):
        return config.agent_id[4:].replace("_", " ").title()[:12]

    # Fallback: use agent_id directly
    return config.agent_id[:12] if config.agent_id else "Agent"


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def _require_fear_role(fear_llm: Any, fear_role: Any) -> None:
    """``create_full_agent``'s fear gate thinks with ``fear_llm`` only on behalf of a named ``CallRole`` (#1227)."""
    from maxim.utils.call_identity import CallRole

    if fear_llm is not None and not isinstance(fear_role, CallRole):
        raise TypeError(f"create_full_agent: fear_role= must be a CallRole when fear_llm= is given, got {fear_role!r}")


def _wrap_fear_gate(instance: Any, config: Any, fear_llm: Any, fear_role: Any) -> None:
    """``create_full_agent``'s Step 4, moved out for rule T (#1227 pays for ``fear_role=``): wrap the executor with
    ``FearGatedExecutor`` when the config asks for a fear gate."""
    if config.with_fear_gate and instance.executor is not None:
        try:
            from maxim.agents.fear_agent import FearAgent
            from maxim.runtime.fear_gate import FearGatedExecutor

            # FearAgent gets the caller's LLM router for code analysis
            # when fear_llm is provided (sim mode).  Otherwise falls
            # back to pattern-matching only (headless, NPC).
            fear_agent = FearAgent(llm=fear_llm, role=fear_role)
            instance.executor = FearGatedExecutor(instance.executor, fear_agent)
        except Exception as e:
            log.warning("Agent %s: FearGatedExecutor failed: %s", config.agent_id, e)


class AgentFactory:
    """Creates independent AgentInstance objects with isolated subsystems.

    Each agent gets its own memory systems, tool registry, and executor.
    The LLM Router is **shared** across all agents (expensive resource)
    but session cost tracking is per-agent.
    """

    def __init__(
        self,
        component_registry: Any | None = None,
        base_data_dir: Path | str | None = None,
    ) -> None:
        self._component_registry = component_registry
        if base_data_dir:
            self._base_data_dir = Path(base_data_dir).expanduser()  # `~` means home (#950)
        else:
            from maxim.utils.paths import RUN_DIR_KINDS, data_home

            self._base_data_dir = data_home() / RUN_DIR_KINDS["agent"]
        self._base_data_dir.mkdir(parents=True, exist_ok=True)

    def create_agent(
        self, config: AgentConfig, *, auto_load: bool = False, _defer_session: bool = False
    ) -> AgentInstance:
        """Create a fully independent agent with its own memory systems.

        Each agent gets:
        - Hippocampus (separate persistence path)
        - NAc (separate causal model)
        - ATL (separate concept layer)
        - MemoryHub (independent coordinator)
        - ToolRegistry (empty — the runtime registers tools per encounter;
          ``config.policy`` is enforced by the Executor that
          ``create_full_agent`` builds, not by the registry)

        Args:
            config: Agent configuration.
            auto_load: If True, restore persisted state from the agent's
                persistence directory.  Used by ``maxim.load.agent()``.
                Default False = always start fresh (``maxim.create.agent()``).
            _defer_session: Internal. ``create_full_agent`` REPLACES the hub
                built here with the bio-stack's, so it defers the session open
                to itself — opening here would open the throwaway skeleton
                (and pay for its full restore twice) while the hub the caller
                keeps stayed closed. See ``AgentInstance.start_session``.

        Raises:
            MemoryCorruptionError: If ``config.on_corrupt == "raise"`` and any
                persisted subsystem file could not be read.  The error names
                every corrupt file so the caller can repair or discard them.
        """
        agent_dir = self._resolve_persistence_dir(config)
        # D17: corruption reports accrue here and are raised together after
        # construction, so the caller sees EVERY bad file, not just the first.
        corrupt: list[dict[str, str]] = []

        # Create memory subsystems
        hippocampus = None
        nac = None
        atl = None
        memory_hub = None

        if auto_load and config.remembers and config.learns:  # only a hub agent has an EC to pair (#1522)
            check_nac_ec_pairing(agent_dir)

        if config.remembers:
            hippocampus = self._create_hippocampus(agent_dir, auto_load=auto_load, corrupt=corrupt)

        if config.learns:
            nac = self._create_nac(agent_dir, auto_load=auto_load, corrupt=corrupt)

        # D17: ATL is restored HERE, not deferred to MemoryHub.on_session_start.
        # load.agent() returns without calling on_session_start, so an ATL that
        # loaded later made the public "restores Hippocampus, NAc, ATL" promise
        # false for every caller that just read the returned object.
        atl = self._create_atl(agent_dir, auto_load=auto_load, corrupt=corrupt)
        # SCN and EC exist only as the hub's stores, and the hub needs a Hippocampus and a NAc: an agent without
        # either builds and reads neither (#1522, owner decision 2026-10-31: no hub, so no hub stores). Probing them
        # anyway reset a learns-only agent's NAc beside an EC it never uses, on every load (the review rounds' audit).
        scn = ec = None
        if hippocampus is not None and nac is not None:
            scn = self._create_scn(agent_dir, auto_load=auto_load, corrupt=corrupt)
            ec = self._create_ec(agent_dir, auto_load=auto_load, corrupt=corrupt)
        memory_hub = self._create_memory_hub(
            hippocampus,
            nac,
            atl,
            scn=scn,
            ec=ec,
            agent_dir=agent_dir,
            agent_id=config.agent_id,
            auto_load=auto_load,
            corrupt=corrupt,
        )

        if corrupt and config.on_corrupt == "warn":
            # The explicit fresh start (load.agent(on_corrupt="fresh"), and this mode's documented
            # contract): keep a copy of each unreadable Hippocampus/ATL file, then let the store save in
            # its place, so the agent persists consistently (#939, owner decision 2026-09-28).
            # #971: NAc, EC and SCN too, and NAc is reset beside an unreadable EC (its biases key on EC
            # node ids).
            hub_ec, hub_scn = ec, scn  # the hub stores, built only for a hub agent

            def _unreadable(entry: str) -> bool:
                return any(c["subsystem"] == entry and c.get("unreadable") for c in corrupt)

            def _failed_otherwise(entry: str) -> bool:
                return any(c["subsystem"] == entry and not c.get("unreadable") for c in corrupt)

            for store, entry in (
                (hippocampus, "hippocampus"),
                (atl, "atl"),
                (nac, "nac"),
                (hub_ec, "ec"),
                (hub_scn, "scn"),
            ):
                # Only an UNREADABLE file (a data error); an OSError is not a licence to replace it.
                if store is not None and _unreadable(entry):
                    # Empties the store, keeps a copy, and saves in its place; if the copy fails the store
                    # still starts empty but saves over the file are refused (logged at ERROR).
                    store.start_fresh_keeping_copy()
                    if entry == "atl":
                        # The hub's session start must not read the corrupt file a second time.
                        store.restored_at_construction = True
                elif store is not None and _failed_otherwise(entry):
                    # Not bad content (an OSError, or a defect outside UNREADABLE_STORE_ERRORS): the file is
                    # left exactly as it is and never claimed, and the store must not run the session on
                    # whatever a load that failed partway put in it (#971 review).
                    store.start_fresh_in_memory()
                    if entry == "atl":
                        # Nor may the hub's session start re-read it into the store just emptied.
                        store.restored_at_construction = True
                    log.error(
                        "Agent %s: %s could not be restored for a reason other than bad content; it starts "
                        "empty and will not save over its file",
                        config.agent_id,
                        entry,
                    )
            # Only beside an EC that started empty: one whose constructor failed (None) read no file, so the NAc's
            # biases still match the ec.json on disk (#1522 delta round 3).
            if hub_ec is not None and _unreadable("ec") and not _unreadable("nac"):
                reset_nac_beside_unreadable_ec(nac, ec=hub_ec)
            elif (
                hub_ec is not None
                and _failed_otherwise("ec")
                and nac is not None
                and not (_unreadable("nac") or _failed_otherwise("nac"))
            ):
                # The EC started empty without its file being bad: the NAc's biases would point at nodes it
                # does not hold. Empty the NAc too; neither file is bad, so neither is copied or saved over.
                nac.start_fresh_in_memory()
                log.error(
                    "Agent %s: its NAc starts empty too, beside an EC that could not be restored", config.agent_id
                )

        if corrupt and config.on_corrupt == "raise":
            # Release the hub before aborting (review fold): its ConceptExtractor
            # worker starts at construction, so raising past it leaks one live
            # thread and the whole Hippocampus/ATL/SCN/EC graph per attempt — and
            # a caller that retries on MemoryCorruptionError retries in a loop.
            # create_full_agent already does this on its own failure path (D16).
            if memory_hub is not None:
                try:
                    memory_hub.shutdown()
                except Exception as e:  # shutdown must not mask the real error
                    log.warning("Failed to shut down MemoryHub while aborting load: %s", e)
            raise _corruption_error(config.agent_id, corrupt)

        tool_registry = self._create_tool_registry()

        # Create entity from component registry if spec provided
        entity = None
        if config.entity_spec and self._component_registry:
            try:
                entity = self._component_registry.instantiate(config.entity_spec)
            except Exception as e:
                log.warning("Agent %s: failed to instantiate entity '%s': %s", config.agent_id, config.entity_spec, e)

        instance = AgentInstance(
            agent_id=config.agent_id,
            role=config.role,
            config=config,
            hippocampus=hippocampus,
            nac=nac,
            atl=atl,
            memory_hub=memory_hub,
            tool_registry=tool_registry,
            entity=entity,
            personality=config.personality,
        )

        # Register a display nickname for sim logging. Prefer entity name
        # (thematic), fall back to personality-derived name, then agent_id.
        nickname = _derive_nickname(config)
        try:
            from maxim.simulation.sim_logger import register_agent_nickname

            register_agent_nickname(config.agent_id, nickname)
        except Exception:
            pass

        # D41 / N2: the instance opens the session it later closes — unless the
        # caller is create_full_agent, which swaps this hub out and opens the real
        # one itself (see AgentInstance.start_session).
        if not _defer_session:
            instance.start_session()

        log.info(
            "Created agent '%s' (nickname='%s', role=%s, remembers=%s, learns=%s)",
            config.agent_id,
            nickname,
            config.role,
            config.remembers,
            config.learns,
        )
        return instance

    def create_npc_agent(
        self,
        npc_name: str,
        entity_ref: str | None = None,
        personality: str = "",
        model_profile: str = "small",
        remembers: bool = True,
        learns: bool = True,
    ) -> AgentInstance:
        """Convenience: create a lightweight NPC agent.

        NPCs get:
        - NO tool gate yet: ``create_agent`` builds no Executor, so an
          ``AgentPermissions`` here would be a field nothing enforces — the
          exact D73 shape. The NPC repertoire (speak, choose, memory_recall,
          think) becomes a real allow-list when Party Mode builds NPC agents
          through ``create_full_agent(with_executor=True)``.
        - Cheaper LLM tier (small by default)
        - Full bio-stack if remembers=True and learns=True
        - Personality injected into system prompt
        """
        config = AgentConfig(
            agent_id=f"npc_{npc_name}",
            role="npc",
            entity_spec=entity_ref,
            model_profile=model_profile,
            policy=None,  # see docstring: no Executor is built, so there is nothing to arm
            personality=personality,
            remembers=remembers,
            learns=learns,
        )
        return self.create_agent(config)

    def create_full_agent(
        self,
        config: AgentConfig,
        *,
        tool_registry: Any = None,
        pain_bus: Any = None,
        fear_llm: Any = None,
        fear_role: Any = None,
        auto_load: bool = False,
    ) -> AgentInstance:
        """Create a fully wired agent with bio-stack, executor, and fear gating.

        This is the F2 canonical agent construction entry point.  It
        composes ``create_agent`` (memory subsystems) with
        ``build_bio_stack`` (bio-pipeline) and ``build_executor``
        (tool execution).  The Z1 design decision means the Executor
        is built ONCE per agent and reused across turns.

        Args:
            config: Agent configuration.  ``with_bio_stack``,
                ``with_executor``, and ``with_fear_gate`` control
                which layers are constructed.
            tool_registry: Pre-built ToolRegistry.  Required when
                ``config.with_executor`` is True.  CLI builds this
                via ``build_tool_registry()`` before calling the factory.
            pain_bus: Pre-built PainBus (sim AUT pattern — sandbox needs
                the bus before the rest of the stack).  When provided,
                ``build_bio_stack`` subscribes standard learners to this
                bus instead of constructing a new one.
            fear_llm: LLM router for FearAgent code analysis.  When
                ``None`` (default), FearAgent uses pattern-matching only.
                Pass the agent's LLM router for full LLM-powered safety
                review (sim mode uses this).
            fear_role: The ``CallRole`` the FearAgent's LLM calls carry (#1227). Required when ``fear_llm``
                is given; checked before any construction, so a missing role is a ``TypeError`` here rather
                than a dropped fear gate inside Step 4's logged fallback.
            auto_load: Restore persisted state on the ``create_agent``
                SKELETON subsystems only. When ``with_bio_stack=True``
                those skeleton instances are discarded and replaced by
                the bio-stack's — whose restore is governed by
                ``config.load_persisted`` (default True), NOT by this
                flag. Bio-stack persistence is always-on: an agent home
                with prior files is restored unless
                ``load_persisted=False``.

        Returns:
            A fully wired AgentInstance.

        Raises:
            ValueError: ``with_executor`` is True but ``tool_registry``
                was not provided.
        """
        if config.with_executor and tool_registry is None:
            raise ValueError("create_full_agent requires tool_registry when config.with_executor=True")
        _require_fear_role(fear_llm, fear_role)
        config.refuse_contradictions()  # again: a flag set after construction skipped __post_init__ (#1225)

        # Step 1: Memory subsystems (hippocampus, NAc, ATL, MemoryHub)
        # The session is DEFERRED here: `with_bio_stack=True` replaces
        # instance.memory_hub below, so opening now would open the throwaway
        # skeleton (paying for its full ATL/AG/cross-layer/embedding restore
        # twice) and leave the hub the caller keeps closed — which is D41/N2
        # again, one layer down. Opened once, on the final hub, before returning.
        instance = self.create_agent(config, auto_load=auto_load, _defer_session=True)
        instance.tool_registry = tool_registry or instance.tool_registry

        # Step 2: Bio-stack (PainBus, ReactionBus, cerebellum, etc.)
        # Bio-stack failure propagates — with_bio_stack=True is an intent,
        # not a preference.  Pre-merge review (Exec #3, Arch #3) flagged
        # the silent-degradation risk of catching here.
        if config.with_bio_stack:
            from maxim.runtime.bio_stack import build_bio_stack

            agent_dir = self._resolve_persistence_dir(config)
            skeleton_memory_hub = instance.memory_hub
            try:
                bio = build_bio_stack(
                    persistence_dir=str(agent_dir),
                    pain_bus=pain_bus,
                    agent_id=config.agent_id,
                    load_persisted=config.load_persisted,
                )
            except BaseException:
                # The fresh skeleton has not loaded persisted memory. Stop
                # only its constructor-owned worker: AgentInstance.shutdown()
                # would save empty Hippocampus/NAc state over existing files.
                if skeleton_memory_hub is not None:
                    try:
                        skeleton_memory_hub.shutdown()
                    except BaseException as cleanup_error:
                        log.warning(
                            "Agent %s: skeleton MemoryHub rollback failed: %s",
                            config.agent_id,
                            cleanup_error,
                        )
                raise
            # Transfer ownership before any further fallible cleanup. If
            # skeleton shutdown is interrupted, instance.shutdown() can now
            # still reach the new bio-stack worker.
            instance.bio_stack = bio
            instance.pain_bus = bio.pain_bus
            # Upgrade memory subsystems from bio-stack (they have
            # persistence wiring that create_agent's versions may lack).
            # The create_agent versions are immediately discarded — this
            # wastes construction (review #4/#7) but is correct.  A
            # _create_agent_skeleton optimization is deferred.
            #
            # This overwrite is safe ONLY because build_bio_stack itself
            # loads persisted state (hippocampus/NAc/EC/cerebellum) —
            # bio.nac IS the restored instance. Before that landed
            # (nac_cross_session_persistence.md), this line silently
            # discarded create_agent's auto-loaded NAc, which is why a
            # save-only persistence patch TRUNCATED every prior session.
            _adopt_bio_stack(instance, bio)
            if skeleton_memory_hub is not None and skeleton_memory_hub is not bio.memory_hub:
                try:
                    skeleton_memory_hub.shutdown()
                except BaseException:
                    try:
                        instance.shutdown()
                    finally:
                        try:
                            skeleton_memory_hub.shutdown()
                        except BaseException as cleanup_error:
                            log.warning(
                                "Agent %s: superseded MemoryHub cleanup failed: %s",
                                config.agent_id,
                                cleanup_error,
                            )
                    raise

        # Step 3: Executor (tool execution with ToolPainBridge)
        if config.with_executor and instance.tool_registry is not None:
            if config.with_executor and not config.with_bio_stack:
                log.warning(
                    "Agent %s: executor without bio-stack produces a learning-disabled agent",
                    config.agent_id,
                )
            from maxim.runtime.bootstrap import build_executor
            from maxim.runtime.tool_policy import require_policy

            active_bio = instance.bio_stack
            # with_pain_bridge controls whether the ToolPainBridge
            # subscribes to the PainBus for out-of-band pain signals.
            # Bridge CONSTRUCTION is always gated on nac (see
            # build_executor docstring): pass nac even when pain_bus
            # is None so the bridge exists for direct attribution
            # (record_tool_complete / record_tool_embodiment_failure).
            _exec_pain_bus = instance.pain_bus if config.with_pain_bridge else None
            try:
                executor = build_executor(
                    instance.tool_registry,
                    pain_bus=_exec_pain_bus,
                    nac=instance.nac,
                    hippocampus=instance.hippocampus,
                    scn=active_bio.scn if active_bio is not None else None,
                    entity_ref=config.embodiment_ref,
                    component_registry=self._component_registry,
                    cerebellum=active_bio.cerebellum if active_bio is not None else None,
                    distributor=active_bio.distributor if active_bio is not None else None,
                    policy=require_policy(config.policy, where="create_full_agent(with_executor=True)"),
                    agent_id=config.agent_id,
                )
                # Review fix (Exec #1): attribute is `embodiment`, not `_embodiment`.
                # The old CLI code had the identical bug — always returned None.
                instance.embodiment = getattr(executor, "embodiment", None)
                instance.executor = executor
                _maybe_wire_body_state(instance)
            except BaseException:
                # The factory owns the partially built bio stack until it
                # returns the instance. Persist/close it before propagating a
                # failed executor or body-state wiring step.
                instance.shutdown()
                raise

        # Step 4: Fear gating (wraps executor with FearGatedExecutor)
        _wrap_fear_gate(instance, config, fear_llm, fear_role)

        # Non-bio-stack construction keeps create_agent's hub, which deferred its
        # open; the bio-stack path already opened above, and start_session is
        # idempotent, so this is the single "every path ends with a session" line.
        instance.start_session()

        log.info(
            "Created full agent '%s' (bio_stack=%s, executor=%s, fear_gate=%s)",
            config.agent_id,
            instance.bio_stack is not None,
            instance.executor is not None,
            config.with_fear_gate and instance.executor is not None,
        )
        return instance

    # -- private subsystem creation -----------------------------------------

    def persistence_dir_for(self, config: AgentConfig) -> Path:
        """The agent's persistence directory, ``~`` expanded (#950), WITHOUT creating it."""
        if config.persistence_dir:
            return Path(config.persistence_dir).expanduser()
        return self._base_data_dir / config.agent_id

    def _resolve_persistence_dir(self, config: AgentConfig) -> Path:
        """Resolve or create per-agent persistence directory."""
        p = self.persistence_dir_for(config)
        p.mkdir(parents=True, exist_ok=True)
        return p

    def _create_hippocampus(
        self, agent_dir: Path, *, auto_load: bool = False, corrupt: list[dict[str, str]] | None = None
    ) -> Any:
        """Create a Hippocampus with per-agent persistence.

        Args:
            agent_dir: Directory for persistence files.
            auto_load: If True, load existing state from disk (used by load.agent).
                       If False, always create fresh (used by create.agent).
        """
        try:
            from maxim.memory.hippocampus import Hippocampus, HippocampusConfig

            hippo_path = agent_dir / "hippocampus.json"
            hippo = Hippocampus(
                HippocampusConfig(
                    persistence_path=str(hippo_path),
                    **resolve_hippocampus_memory_kwargs(),
                )
            )
            if auto_load and hippo_path.exists():
                try:
                    hippo.load(str(hippo_path))
                except Exception as e:  # D17: report, never swallow silently
                    _note_corruption(corrupt, "hippocampus", hippo_path, e)
            return hippo
        except Exception as e:
            # Review fold: report, don't just warn — a subsystem that could not be
            # built is a subsystem that was NOT restored, which is exactly what
            # on_corrupt="raise" exists to refuse to do silently.
            log.warning("Failed to create Hippocampus: %s", e)
            _note_corruption(corrupt, "hippocampus", agent_dir / "hippocampus.json", e)
            return None

    def _create_nac(
        self, agent_dir: Path, *, auto_load: bool = False, corrupt: list[dict[str, str]] | None = None
    ) -> Any:
        """Create a NAc with per-agent persistence.

        Args:
            agent_dir: Directory for persistence files.
            auto_load: If True, load existing state from disk.
        """
        try:
            from maxim.decisions.nac import NAc, NACConfig

            nac_path = str(agent_dir / "nac.json")
            nac = NAc(NACConfig(persistence_path=nac_path))
            if auto_load and (agent_dir / "nac.json").exists():
                # D17: report, never swallow silently. The recovery (keep a copy, start empty, save in
                # its place) is create_agent's, and only under on_corrupt="warn" (#971).
                try:
                    nac.load(nac_path)
                except Exception as e:
                    _note_corruption(corrupt, "nac", Path(nac_path), e)
            return nac
        except Exception as e:
            # Construction itself failed (the load's own failures are noted above):
            # report it so on_corrupt="raise" sees a subsystem that was NOT built.
            log.warning("Failed to create NAc: %s", e)
            _note_corruption(corrupt, "nac", agent_dir / "nac.json", e)
            return None

    def _create_atl(
        self, agent_dir: Path, *, auto_load: bool = False, corrupt: list[dict[str, str]] | None = None
    ) -> Any:
        """Create an ATL with per-agent persistence, restoring it when asked.

        D17: this used to construct the ATL with a persistence path but never
        read it, leaving the restore to ``MemoryHub.on_session_start()``.
        ``maxim.load.agent()`` returns before that runs, so its documented
        "restores Hippocampus, NAc, ATL" promise was false for ATL.
        """
        try:
            from maxim.memory.atl import ATL, ATLConfig

            atl_path = agent_dir / "atl.json"
            atl = ATL(ATLConfig(persistence_path=str(atl_path), memory_strategy=resolve_memory_strategy()))
            if auto_load and atl_path.exists():
                try:
                    atl.load(str(atl_path))
                    # Tell MemoryHub.on_session_start it must not re-read this
                    # file: ATL.load_state CLEARS before restoring, so a second
                    # read would wipe anything the caller stored between
                    # load.agent() returning and the session starting — a window
                    # this restore itself creates (review fold).
                    atl.restored_at_construction = True
                except Exception as e:
                    _note_corruption(corrupt, "atl", atl_path, e)
            return atl
        except Exception as e:
            log.warning("Failed to create ATL: %s", e)
            _note_corruption(corrupt, "atl", agent_dir / "atl.json", e)
            return None

    def _create_memory_hub(
        self,
        hippocampus: Any | None,
        nac: Any | None,
        atl: Any | None,
        *,
        scn: Any | None,
        ec: Any | None,
        agent_dir: Path | None = None,
        agent_id: str,
        auto_load: bool = False,
        corrupt: list[dict[str, str]] | None = None,
    ) -> Any:
        """Create a MemoryHub over the agent's stores, or None when a store it needs is absent."""
        # The hub needs both a Hippocampus and a NAc. An agent without one (remembers=False or learns=False) has
        # no hub, by design: its shutdown saves its stores itself, and it gets no session-end decay or
        # consolidation (#1522, owner decision 2026-10-31; #1366). A store that failed to build was already
        # reported as its own corruption entry, so a hub attempt here could only add a false "corrupt
        # memory_hub" entry, which on_corrupt="raise" turned into a refusal to build the agent. create_agent builds
        # SCN and EC only for an agent with both stores; one that failed to build was reported under its own name.
        if hippocampus is None or nac is None or scn is None or ec is None:  # spelled out so mypy narrows
            stores = (("Hippocampus", hippocampus), ("NAc", nac), ("SCN", scn), ("EC", ec))
            missing = [name for name, store in stores if store is None]
            log.debug("Agent %s: no %s, so no MemoryHub", agent_id, " or ".join(missing))
            return None
        try:
            from maxim.integration.memory_hub import build_memory_hub

            # build_memory_hub calls .connect() internally, so NPC agents
            # now get PlanHistoryBridge + EscalationLearningBridge +
            # FearCircuitBridge.  Pre-Wave-2 these were permanently dead
            # (bare MemoryHub() with no .connect() call).  See
            # memory_hub_unification.md Gap B.
            return build_memory_hub(
                hippocampus=hippocampus,
                scn=scn,
                nac=nac,
                ec=ec,
                atl=atl,
                agent_id=agent_id,
                load_persisted=auto_load,  # a fresh agent restores nothing at session start either (#972)
            )
        except Exception as e:
            log.warning("Failed to create MemoryHub: %s", e)
            _note_corruption(corrupt, "memory_hub", agent_dir / "memory_hub" if agent_dir else Path("memory_hub"), e)
            return None

    def _create_scn(
        self, agent_dir: Path | None, *, auto_load: bool = False, corrupt: list[dict[str, str]] | None = None
    ) -> Any:
        """Create the agent's SCN, restoring it when ``auto_load``; None (reported) when it cannot be built."""
        try:
            from maxim.time.scn import SCN

            # F0.5: SCN persistence path is bound at construction time, not
            # late-assigned. The old pattern
            #   scn = SCN(); scn._persistence_path = str(agent_dir / ...)
            # had a race window under concurrent agent construction where
            # two agents could overwrite each other's path binding. Passing
            # it to the constructor eliminates the window.
            scn_path_str: str | None = None
            if agent_dir is not None:
                scn_path_str = str(agent_dir / "scn.json")
            scn = SCN(persistence_path=scn_path_str)
            # D28 (1.2 gate 8(c)): the restore is gated on ``auto_load`` like
            # every other subsystem — ``create.agent()``'s documented contract
            # is "always start fresh", and until 2026-09-05 SCN alone leaked
            # the previous session's temporal state through it, making the
            # fresh/loaded distinction incoherent (and the Oasis ingestion
            # contract undefinable: what a bundle merges INTO must be known).
            # The persistence path stays bound either way: a fresh agent in an
            # empty home still SAVES its temporal state at session end. Over an
            # existing scn.json it never read, that save is refused (#971) --
            # create.agent refuses such a home up front.
            if scn_path_str is not None and auto_load:
                scn_file = Path(scn_path_str)
                if scn_file.exists():
                    try:
                        scn.load(scn_path_str)
                    except Exception as e:  # D17: report, never swallow silently
                        _note_corruption(corrupt, "scn", scn_file, e)
            return scn
        except Exception as e:
            log.warning("Failed to create SCN: %s", e)
            _note_corruption(corrupt, "scn", agent_dir / "scn.json" if agent_dir else Path("scn.json"), e)
            return None

    def _create_ec(
        self, agent_dir: Path | None, *, auto_load: bool = False, corrupt: list[dict[str, str]] | None = None
    ) -> Any:
        """Create an EntorhinalCortex, restoring it alongside the NAc.

        Review fold (cross-confirmed). This used to be a bare
        ``EntorhinalCortex()`` — no path, no load — so ``load.agent()`` returned a
        RESTORED NAc bolted to a FRESH EC. NAc's ``reward_bias`` /
        ``cluster_reward_bias`` are keyed by EC node ids, so that is exactly the
        dangling-bias state D2 exists to prevent, produced by the same commit that
        fixed D2's CLI half. ``build_bio_stack`` already restores the pair for full
        agents; this closes the skeleton path that ``load.agent()`` actually uses.
        """
        from maxim.similarity.ec import ECConfig, EntorhinalCortex

        ec_path = agent_dir / "ec.json" if agent_dir is not None else Path("ec.json")
        try:
            if agent_dir is None:
                return EntorhinalCortex()
            ec = EntorhinalCortex(config=ECConfig(persistence_path=str(ec_path)))
        except Exception as e:
            log.warning("Failed to create EntorhinalCortex: %s", e)
            _note_corruption(corrupt, "ec", ec_path, e)
            return None
        if auto_load and ec_path.exists():
            try:
                ec.load(str(ec_path))
            except Exception as e:
                # EC.load mutates _lsh -> _inverted -> _signatures -> substrate nodes in sequence, so a
                # mid-load raise leaves an inconsistent EC. Under on_corrupt="warn" create_agent empties
                # it (set_aside_unreadable_file); under "raise" the agent is discarded (#971).
                _note_corruption(corrupt, "ec", ec_path, e)
        return ec

    def _create_tool_registry(self) -> Any:
        """Create an empty ToolRegistry.

        Tools are registered by the runtime (DM, generative runner, etc.)
        based on the encounter; restriction is NOT the registry's job —
        ``AgentConfig.policy`` is enforced by the Executor.
        """
        try:
            from maxim.tools.registry import ToolRegistry

            return ToolRegistry()
        except Exception as e:
            log.warning("Failed to create ToolRegistry: %s", e)
            return None
