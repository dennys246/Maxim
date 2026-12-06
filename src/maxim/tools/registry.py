from __future__ import annotations

import builtins  # ToolRegistry.list() shadows the builtin in its own annotations: they say builtins.list
import logging
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Iterable

from maxim.exceptions import ToolEffectRefused

from .base import (
    Effect,
    Tool,
    bounded_actuation_of,
    call_effect_of,
    effect_mismatch,
    effect_names,
    effect_of,
    exceeds,
    warn_invalid_effect_once,
)

logger = logging.getLogger(__name__)

# ── Tool alias map ────────────────────────────────────────────────────────
# LLMs (especially small ones) hallucinate tool names from their training
# data rather than using the registered tool list.  This map silently
# redirects common hallucinations to the correct registered tool.
#
# How to expand: add entries mapping the hallucinated name (lowercase) to
# the registered tool name.  The executor normalises the incoming name to
# lowercase before lookup, so casing variations are handled automatically.
#
# See also: docs/troubleshooting/tool_aliases.md
TOOL_ALIASES: dict[str, str] = {
    # Memory / recall → memory_recall
    "remember": "memory_recall",
    "recall": "memory_recall",
    "recall_memory": "memory_recall",
    "search_memory": "memory_recall",
    # Speech / dialogue → say
    "speech_recognition": "say",
    "speechrecognition": "say",
    "speech": "say",
    "dialogue": "say",
    "talk": "say",
    # NLP / analysis → think
    "natural_language_processing": "think",
    "nlp": "think",
    "nlp_extractor": "think",
    "nlp_understanding": "think",
    "reflection": "think",
    "analyze_text": "think",
    "research": "think",
    # Dialogue parsing → think
    "dialogue_parser": "think",
    "dialogueparser": "think",
    "parse_dialogue": "think",
    # Internet search → memory_recall (in sim, there's no internet)
    "internet_search": "memory_recall",
    "web_search": "memory_recall",
    # Choice / decision → choose (DM campaigns)
    "pick": "choose",
    "select": "choose",
    "decide": "choose",
    "choose_option": "choose",
    "make_choice": "choose",
    "reflect": "think",
    # Inspection / observation → examine
    "inspect": "examine",
    "look": "examine",
    "observe": "examine",
    "look_at": "examine",
    "investigate": "examine",
}

# Guard mutations of TOOL_ALIASES for thread safety. Single-key reads
# (dict.get) are atomic under CPython's GIL, but multi-key mutations
# (update, pop in a loop) need serialization against concurrent readers.
_TOOL_ALIASES_LOCK = threading.RLock()


def resolve_tool_alias(registry: Any, tool_name: str) -> str:
    """The tool a call named *tool_name* runs: itself when *registry* holds it, else its ``TOOL_ALIASES`` target when
    the registry holds that, else itself (unresolved). The ONE alias resolver (#1729): ``Executor.resolve_tool_name``
    and the autonomy controller's :class:`ToolResolver` both call it, so there is no second copy of the alias rule.
    Reads the registry as it is NOW, through ``find`` (``None`` for an unknown name; never ``get``, whose sim form
    answers an unknown name with a decoy)."""
    if registry.find(tool_name) is not None:
        return tool_name
    alias_target = TOOL_ALIASES.get(str(tool_name).lower())
    if alias_target and registry.find(alias_target) is not None:
        return alias_target
    return tool_name


# Default cap on simultaneously active *scene* tools to prevent prompt overflow.
# Core tools (registered via register()) are excluded from this count.
DEFAULT_ACTIVE_TOOL_CAP = 20

_NO_TOOL_DESCRIPTIONS: Mapping[str, Mapping[str, Any]] = MappingProxyType({})


# What a voice-origin call may cause without a typed confirmation (#1729, owner decision O1): reads, Maxim's own
# state, and actuation, where an ACTUATE call passes only if its tool declares ``bounded_actuation``.
VOICE_CEILING: Effect = Effect.READ | Effect.SELF_SCOPE | Effect.ACTUATE


class ToolResolver:
    """What the autonomy controller asks about a call's tool (#1729): its effect for these params and whether it is
    a bounded actuation, and so whether a voice turn may run it unconfirmed.

    Built from the run's ``ToolRegistry`` (never an executor: several controllers are built before theirs) and read
    LIVE at each verdict, since sim tools are leased onto the registry after the controller is built. A name goes
    through :func:`resolve_tool_alias` first (the executor's own rule), then ``find`` (``None`` for an unknown name;
    never ``get``, whose sim form answers with a decoy). An unresolved name is ``Effect.ALL`` and unbounded."""

    def __init__(self, registry: Any) -> None:
        if registry is None:
            raise TypeError("ToolResolver needs a registry; pass UNBOUND_TOOL_RESOLVER where there is none")
        self._registry = registry

    def _tool(self, tool_name: str) -> Any:
        return self._registry.find(resolve_tool_alias(self._registry, str(tool_name or "")))

    def call_effect(self, tool_name: str, params: Any) -> Effect:
        """The call's effect (``call_effect_of``: the record, narrowed by ``effect_for``); ``ALL`` when unresolved."""
        tool = self._tool(tool_name)
        return Effect.ALL if tool is None else call_effect_of(tool, params)

    def bounded_actuation(self, tool_name: str) -> bool:
        """Whether the call's tool declared ``bounded_actuation``; False when unresolved."""
        tool = self._tool(tool_name)
        return tool is not None and bounded_actuation_of(tool)

    def within_voice_ceiling(self, tool_name: str, params: Any) -> bool:
        """Whether a voice-origin call may run without a typed confirmation: its effect within :data:`VOICE_CEILING`,
        and an ACTUATE call only on a ``bounded_actuation`` tool."""
        effect = self.call_effect(tool_name, params)
        if exceeds(effect, VOICE_CEILING):
            return False
        return not (effect & Effect.ACTUATE) or self.bounded_actuation(tool_name)


class _UnboundToolResolver(ToolResolver):
    """The resolver for a controller built where no registry exists (#1729): every tool is ``Effect.ALL`` and
    unbounded, so every voice-origin call needs a typed confirmation (fail-closed). There is no later setter."""

    def __init__(self) -> None:  # noqa: D107 - no registry by design
        self._registry = None

    def call_effect(self, tool_name: str, params: Any) -> Effect:
        return Effect.ALL

    def bounded_actuation(self, tool_name: str) -> bool:
        return False


UNBOUND_TOOL_RESOLVER: ToolResolver = _UnboundToolResolver()


def _token_overlap(a: str, b: str) -> float:
    """Score similarity between two strings using token + substring overlap."""
    a_lower = a.lower().replace("_", " ").replace("-", " ")
    b_lower = b.lower().replace("_", " ").replace("-", " ")

    a_tokens = set(a_lower.split())
    b_tokens = set(b_lower.split())

    # Exact substring match scores highest
    if a_lower in b_lower or b_lower in a_lower:
        return 0.9

    # Token overlap (Jaccard-ish)
    if not a_tokens or not b_tokens:
        return 0.0
    intersection = a_tokens & b_tokens
    union = a_tokens | b_tokens
    return len(intersection) / len(union)


class EffectAdmission:
    """The effect ceiling and admission check shared by :class:`ToolRegistry` and ``simulation.tools.SimToolRegistry``
    (#1315 item 2, atonia notes §2.2).

    The ceiling is fixed at construction (a read-only property, ``ALL`` by default). Admission is layer 1 and
    best-effort structural: every in-tree write calls :meth:`_admit`. Dispatch is the authoritative check, so an
    out-of-tree subclass that skips this is still refused there.

    Every refusal is logged HERE, as it is raised (a ``tool_effect_refused`` WARNING carrying the tool, its effect,
    the ceiling and the reason), so a caller's broad ``except Exception`` around ``register`` cannot make one silent.
    """

    _ceiling: Effect = Effect.ALL

    def _set_ceiling(self, ceiling: Effect) -> None:
        if not isinstance(ceiling, Effect):
            raise TypeError(f"a registry ceiling must be a maxim.tools.base.Effect, got {ceiling!r}")
        self._ceiling = ceiling

    @property
    def ceiling(self) -> Effect:
        """The effects this registry admits. Fixed at construction."""
        return self._ceiling

    def _refuse(self, tool: Tool, why: str) -> ToolEffectRefused:
        """Log the refusal and return the exception for the caller to raise."""
        exc = ToolEffectRefused(
            f"{why} (ceiling {effect_names(self._ceiling)})",
            tool_name=str(getattr(tool, "name", "?")),
            effect=effect_names(effect_of(tool)),
            ceiling=effect_names(self._ceiling),
        )
        logger.warning(
            "tool %r refused: %s",
            exc.tool_name,
            exc,
            extra={
                "event": "tool_effect_refused",
                "data": {"tool": exc.tool_name, "effect": exc.effect, "ceiling": exc.ceiling, "reason": why},
            },
        )
        return exc

    def _admit(self, tool: Tool, existing: Tool | None) -> None:
        """Raise :class:`ToolEffectRefused` unless *tool* may be registered over *existing* (the tool already under
        its name, or ``None``).

        - A class whose own ``effect`` no longer matches its record (reassigned after creation, or never a valid
          ``Effect``) counts as ``ALL``: admitted under ``ALL`` with one WARNING (owner decision V15), refused below.
        - Under ``ALL``, a replacement by a different class is allowed (``register_tool`` needs it) and logged; below
          ``ALL`` any replacement refuses. A deregister followed by a register is not a replacement: the effect
          bound still holds for the new tool.
        """
        all_ceiling = self._ceiling == Effect.ALL
        mismatch = effect_mismatch(tool)
        if mismatch is not None:
            if not all_ceiling:
                raise self._refuse(tool, mismatch)
            warn_invalid_effect_once(type(tool), mismatch)
        effect = effect_of(tool)
        if exceeds(effect, self._ceiling):
            raise self._refuse(tool, f"effect {effect_names(effect)} exceeds the ceiling")
        if existing is None or existing is tool:
            return
        if not all_ceiling:
            raise self._refuse(tool, f"it would replace the registered {type(existing).__qualname__}")
        if type(existing) is not type(tool):
            logger.warning(
                "tool %r: %s replaces %s",
                tool.name,
                type(tool).__qualname__,
                type(existing).__qualname__,
                extra={
                    "event": "tool_replaced",
                    "data": {
                        "tool": tool.name,
                        "new": f"{type(tool).__module__}.{type(tool).__qualname__}",
                        "old": f"{type(existing).__module__}.{type(existing).__qualname__}",
                        "new_effect": effect_names(effect_of(tool)),
                        "old_effect": effect_names(effect_of(existing)),
                    },
                },
            )

    def _admit_all(self, tools: Iterable[Tool], registered: Mapping[str, Tool]) -> None:
        """Admit every tool of a batch before any is written, each against the tool it would replace: an earlier
        one in the batch, else the one in *registered*. Caller MUST hold the registry's lock, if it has one."""
        staged: dict[str, Tool] = {}
        for tool in tools:
            existing = staged.get(tool.name)
            if existing is None:
                existing = registered.get(tool.name)
            self._admit(tool, existing)
            staged[tool.name] = tool


@dataclass
class _SceneMeta:
    """Per-tool scene metadata (internal)."""

    scene_id: str
    registered_at: float = field(default_factory=time.monotonic)
    active: bool = True


class ToolRegistry(EffectAdmission):
    """Thread-safe tool registry with scene-scoped activation.

    Uses RLock so methods that call other methods (e.g., register calling
    list for collision detection) don't deadlock.

    Scene-scoped tools can be activated/deactivated by scene transition.
    Deactivated tools remain in the registry for re-activation — they are
    never deleted mid-session.  An active tool cap (applied to *scene*
    tools only — core tools are exempt) prevents prompt overflow in long
    campaigns; when registering a new scene would exceed the cap, the
    oldest scene is auto-deactivated first.
    """

    def __init__(
        self,
        tools: Iterable[Tool] | None = None,
        *,
        active_tool_cap: int = DEFAULT_ACTIVE_TOOL_CAP,
        ceiling: Effect = Effect.ALL,
    ) -> None:
        self._set_ceiling(ceiling)
        self._tools: dict[str, Tool] = {}
        self._scene_meta: dict[str, _SceneMeta] = {}
        self._active_tool_cap = active_tool_cap
        self._lock = threading.RLock()
        if tools:
            for tool in tools:
                self.register(tool)

    # ── Core registration ───────────────────────────────────────────────

    def register(self, tool: Tool, *, kind: str | None = None) -> None:
        """Register a tool. Optionally override its declared ``kind``.

        ``kind`` is a backstop for callers that wrap an existing Tool
        instance whose own ``kind`` is wrong for this registration site
        (e.g., wiring an SEM-derived tool as a core tool in a test
        harness). When ``kind`` is ``None`` (default), the tool's
        declared ``kind`` class attribute is preserved untouched.

        Tools registered via plain ``register()`` have no scene scope
        and are always active (the historical "core tool" semantics).
        Scene-scoped lifecycle is handled separately via
        ``register_scene_tools``.

        The override uses ``object.__setattr__`` so frozen-dataclass
        third-party ``Tool`` subclasses (rare today but possible per
        the plan's Open Question #3) survive the assignment. Plain
        ``tool.kind = kind`` would raise ``FrozenInstanceError`` on a
        ``@dataclass(frozen=True)`` subclass.
        """
        with self._lock:
            self._admit(tool, self._tools.get(tool.name))
            if kind is not None:
                # Override the instance's kind — useful when a registration
                # site has more authoritative provenance than the tool's
                # class default. Use object.__setattr__ for frozen-
                # subclass safety.
                object.__setattr__(tool, "kind", kind)
            self._tools[tool.name] = tool

    def register_many(self, tools: Iterable[Tool]) -> None:
        """Register *tools* as core tools, all or nothing: every tool is admitted (#1315 item 2) before any is
        registered, so one refusal leaves the registry as it was."""
        batch = builtins.list(tools)
        with self._lock:
            self._admit_all(batch, self._tools)
            for tool in batch:
                self._tools[tool.name] = tool

    def get(self, name: str) -> Tool:
        with self._lock:
            if name not in self._tools:
                raise KeyError(f"Tool not registered: {name}")
            return self._tools[name]

    def find(self, name: str) -> Tool | None:
        """The tool registered as *name* (active or deactivated), or ``None``: one lookup under the lock.

        For a caller that must not race a concurrent :meth:`deregister` (the DM thread deregisters scene tools
        while the AUT dispatches): checking :meth:`list_all` and then calling :meth:`get` can raise
        ``KeyError`` between the two (#1261 review). :meth:`get` still raises on a miss for dispatch, which
        reports an unregistered tool.
        """
        with self._lock:
            return self._tools.get(name)

    def deregister(self, name: str) -> bool:
        """Remove a tool by name. Returns True if found and removed."""
        with self._lock:
            self._scene_meta.pop(name, None)
            return self._tools.pop(name, None) is not None

    # ── Listing ─────────────────────────────────────────────────────────

    def list(self) -> builtins.list[str]:
        """Return names of all **active** tools.

        Tools deactivated by scene transition are excluded.  Core tools
        (registered via ``register()``) are always active.
        """
        with self._lock:
            return [name for name in self._tools if name not in self._scene_meta or self._scene_meta[name].active]

    def advertised(self) -> builtins.list[str]:
        """Active tools the prompt may offer the model: :meth:`list` minus ``advertised = False`` decoys (#1042).

        A decoy stays registered, so a stray call still dispatches to it and gets its redirect.
        """
        with self._lock:
            return [name for name in self.list() if getattr(self._tools[name], "advertised", True)]

    def tool_descriptions(self) -> Mapping[str, Mapping[str, Any]]:
        """This registry's agent's own tool descriptions, layered over ``TOOL_DESCRIPTIONS`` (#1260): none.

        Only the simulation narrator's registry carries any (``SimToolRegistry.tool_descriptions``). Read through
        ``runtime/loop_state.py::tool_description_overlay`` at loop setup; every registry an executor holds must define it,
        or the run fails at setup.
        """
        return _NO_TOOL_DESCRIPTIONS

    def list_all(self) -> builtins.list[str]:
        """Return names of ALL tools, including deactivated scene tools."""
        with self._lock:
            return list(self._tools.keys())

    # ── Scene-scoped registration ───────────────────────────────────────

    def register_scene_tools(
        self,
        tools: builtins.list[Tool],
        scene_id: str,
    ) -> builtins.list[str]:
        """Register tools under a scene scope.

        All tools are marked active.  If the active *scene* tool count
        would exceed ``active_tool_cap``, the oldest active scene is
        auto-deactivated first.  Core tools are excluded from the cap.

        Returns list of auto-deactivated scene IDs (empty if none).
        """
        with self._lock:
            return self._register_scene_locked(tools, scene_id)

    def deactivate_scene(self, scene_id: str) -> int:
        """Deactivate all tools belonging to *scene_id*.

        Returns the number of tools deactivated.
        """
        with self._lock:
            return self._deactivate_scene_locked(scene_id)

    def deactivate_tool(self, name: str) -> bool:
        """Deactivate a single tool (set active=False).

        Per-tool deactivation for LRU eviction.  Scenes remain the
        unit of *bulk* activation; this method enables individual
        deactivation for tools that haven't been used recently.

        Returns True if the tool was found and deactivated.
        """
        with self._lock:
            meta = self._scene_meta.get(name)
            if meta is not None and meta.active:
                meta.active = False
                return True
            return False

    def activate_scene(self, scene_id: str) -> builtins.list[str]:
        """Re-activate all tools belonging to *scene_id*.

        Enforces the active tool cap — if re-activation would exceed the
        cap, the oldest *other* active scene is auto-deactivated first.

        Returns list of auto-deactivated scene IDs (empty if none).
        """
        with self._lock:
            # Count how many tools this scene would add.
            scene_tool_count = sum(
                1 for meta in self._scene_meta.values() if meta.scene_id == scene_id and not meta.active
            )
            if scene_tool_count == 0:
                return []

            deactivated: list[str] = []
            active_scene_count = self._count_active_scene_tools()
            would_be = active_scene_count + scene_tool_count

            while would_be > self._active_tool_cap and self._active_tool_cap > 0:
                oldest = self._find_oldest_active_scene(exclude=scene_id)
                if oldest is None:
                    break
                n = self._deactivate_scene_locked(oldest)
                would_be -= n
                deactivated.append(oldest)
                logger.info(
                    "Deactivated scene %r tools (%d tools) during re-activation to stay within active tool budget (%d)",
                    oldest,
                    n,
                    self._active_tool_cap,
                )

            # Now activate.
            for meta in self._scene_meta.values():
                if meta.scene_id == scene_id and not meta.active:
                    meta.active = True

            return deactivated

    def get_active_tools(self) -> builtins.list[Tool]:
        """Return Tool objects for all active tools."""
        with self._lock:
            return [
                self._tools[name]
                for name in self._tools
                if name not in self._scene_meta or self._scene_meta[name].active
            ]

    def get_scene_tools(self, scene_id: str) -> builtins.list[str]:
        """Return tool names belonging to a specific scene."""
        with self._lock:
            return [name for name, meta in self._scene_meta.items() if meta.scene_id == scene_id]

    def get_active_scenes(self) -> builtins.list[str]:
        """Return scene IDs that have at least one active tool."""
        with self._lock:
            scenes: set[str] = set()
            for meta in self._scene_meta.values():
                if meta.active:
                    scenes.add(meta.scene_id)
            return sorted(scenes)

    def get_tool_scene(self, tool_name: str) -> str | None:
        """Return the scene_id for a tool, or None if it's a core tool."""
        with self._lock:
            meta = self._scene_meta.get(tool_name)
            return meta.scene_id if meta is not None else None

    def is_tool_active(self, tool_name: str) -> bool:
        """Check whether a tool is currently active."""
        with self._lock:
            if tool_name not in self._tools:
                return False
            meta = self._scene_meta.get(tool_name)
            return meta is None or meta.active

    # ── Metadata-aware enumeration (W1 sense_tool_registry MVP) ─────────

    def get_auto_fire_tools(self) -> builtins.list[Tool]:
        """Return all registered tools with ``auto_fire=True``.

        Used by the agent loop's auto-sense dispatch to drive tools
        whose ``execute()`` runs implicitly each tick (the result is
        injected into the next prompt as passive perception rather than
        logged as a chosen action). The dispatcher's bypass of
        ``actions.jsonl`` is gated on this metadata, replacing the
        pre-W1 hardcoded ``sense_presence`` lookup. See
        [docs/plans/deferred/sense_tool_registry.md].
        """
        with self._lock:
            return [t for t in self._tools.values() if getattr(t, "auto_fire", False)]

    def get_tools_by_kind(self, kind: str) -> builtins.list[Tool]:
        """Return all registered tools whose ``kind`` matches.

        Includes both active and deactivated tools — the caller decides
        whether to filter further by ``is_tool_active``. Used today by
        the prompt builder to find SEM-derived tools that are knowable
        but inactive (grayscale visibility).
        """
        with self._lock:
            return [t for t in self._tools.values() if getattr(t, "kind", "core-universal") == kind]

    # ── Search ──────────────────────────────────────────────────────────

    def find_similar(self, name: str, limit: int = 2) -> builtins.list[str]:
        """Find registered tools with names similar to *name*.

        Searches ALL tools (including deactivated) so the agent can get
        suggestions about tools it may have used in prior scenes.
        """
        with self._lock:
            tools_snapshot = list(self._tools.items())

        scored: list[tuple[float, str]] = []
        for tool_name, tool in tools_snapshot:
            # Score against tool name
            name_score = _token_overlap(name, tool_name)
            # Score against description tokens
            desc = getattr(tool, "description", "") or ""
            desc_score = _token_overlap(name, desc) * 0.5  # weight lower
            score = max(name_score, desc_score)
            if score > 0.05:
                scored.append((score, tool_name))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [t for _, t in scored[:limit]]

    # ── Private helpers ─────────────────────────────────────────────────

    def _register_scene_locked(self, tools: builtins.list[Tool], scene_id: str) -> builtins.list[str]:
        """Register scene tools with cap enforcement. Caller MUST hold self._lock.

        All or nothing: every tool is admitted (§2.2) before any scene is evicted or any tool registered.
        """
        self._admit_all(tools, self._tools)
        deactivated_scenes: list[str] = []

        active_scene_count = self._count_active_scene_tools()
        would_be = active_scene_count + len(tools)

        # Auto-deactivate oldest scenes until we're under cap.
        while would_be > self._active_tool_cap and self._active_tool_cap > 0:
            oldest_scene = self._find_oldest_active_scene(exclude=scene_id)
            if oldest_scene is None:
                break  # No more scenes to deactivate
            n_deactivated = self._deactivate_scene_locked(oldest_scene)
            would_be -= n_deactivated
            deactivated_scenes.append(oldest_scene)
            logger.info(
                "Deactivated scene %r tools (%d tools) to stay within active tool budget (%d)",
                oldest_scene,
                n_deactivated,
                self._active_tool_cap,
            )

        if would_be > self._active_tool_cap and self._active_tool_cap > 0:
            logger.warning(
                "Active scene tool count (%d) exceeds cap (%d) — no more scenes to evict",
                would_be,
                self._active_tool_cap,
            )

        # Register the new tools.
        now = time.monotonic()
        for tool in tools:
            self._tools[tool.name] = tool
            self._scene_meta[tool.name] = _SceneMeta(
                scene_id=scene_id,
                registered_at=now,
                active=True,
            )

        return deactivated_scenes

    def _count_active_scene_tools(self) -> int:
        """Count active tools that belong to a scene (excludes core tools).

        Caller MUST hold self._lock.
        """
        return sum(1 for meta in self._scene_meta.values() if meta.active)

    def _deactivate_scene_locked(self, scene_id: str) -> int:
        """Deactivate tools for a scene. Caller MUST hold self._lock."""
        count = 0
        for meta in self._scene_meta.values():
            if meta.scene_id == scene_id and meta.active:
                meta.active = False
                count += 1
        return count

    def _find_oldest_active_scene(self, *, exclude: str | None = None) -> str | None:
        """Find the active scene with the earliest registration timestamp.

        Caller MUST hold self._lock.
        """
        oldest_time = float("inf")
        oldest_scene: str | None = None
        for meta in self._scene_meta.values():
            if not meta.active:
                continue
            if meta.scene_id == exclude:
                continue
            if meta.registered_at < oldest_time:
                oldest_time = meta.registered_at
                oldest_scene = meta.scene_id
        return oldest_scene
