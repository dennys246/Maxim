# Maxim Extension API

Stable extension points for third-party packages and end-user code. Anything on this page is part of the 1.0 contract — surfaces marked **stable** will not break in 1.x. Surfaces marked **experimental** may change without a major-version bump; the experimental tag is also documented in the relevant docstring.

If you're extending Maxim against a surface **not** on this page, expect breakage on minor-version upgrades.

This page documents **extension surfaces** — what third parties plug INTO Maxim. For the **stability contract on the verbs Maxim exposes outward** (what callers consume), see [stable_api.md](stable_api.md). The two pages are siblings: this one for plugin/extension authors, that one for callers using `maxim.run()` / `maxim.imagine()` / `maxim.campaign()` etc.

## Index

| # | Extension point | Stability | Where to plug in |
|---|---|---|---|
| 1 | Robot drivers | stable | [`maxim.robots` entry-point group](#1-robot-drivers) |
| 2 | Custom tools | stable | [`Tool` ABC + `register_tool` / `@tool`](#2-custom-tools) |
| 3 | Custom LLM backends | stable | [`runtime/lane_backends.py::BACKEND_CLASSES`](#3-custom-llm-backends) |
| 4 | Custom percept sources | stable | [`PerceptSource` protocol](#4-custom-percept-sources) |
| 5 | Custom action sinks | stable | [`ActionSink` protocol](#5-custom-action-sinks) |
| 6 | Bio-system bridges | experimental | [`PainBus.subscribe` / `ReactionBus.subscribe`](#6-bio-system-bridges) |
| 7 | Event subscriptions | experimental | [`maxim.on(event_name, callback)`](#7-event-subscriptions) |
| 8 | Custom personas | ⛔ REMOVED in 1.1 | [`maxim.register_persona(...)` raises](#8-custom-personas-removed) |

---

## 1. Robot drivers

**Stability:** stable. Plugin discovery and the `RobotController` ABC are part of the 1.0 contract.

The `maxim.robots` Python entry-point group is the canonical way to add support for a new robot. Any package that registers an entry point in this group is auto-discovered by `RobotRegistry` at startup — no core code changes needed.

**Reserved names (#1806 D18, owner 2026-11-30).** `reachy_mini` and `simulated` are built-in controller types, and built-ins always win: an entry point under either name is not loaded (one WARNING), and `RobotRegistry.register_controller_type` raises `BuiltinControllerTypeTaken` for any other class under it, so a plugin can never replace the Reachy controller and its motion-safety clamps. Register yours under its own name.

### Minimal example

```toml
# In your plugin package's pyproject.toml
[project.entry-points."maxim.robots"]
atlas = "maxim_atlas.controller:AtlasController"
```

```python
# maxim_atlas/controller.py
from maxim.hardware import (
    RobotController,
    MotionTarget,
    PixelTarget,
    RobotCapabilities,
    MotionCapability,
    StreamCapability,
)


class AtlasController(RobotController):
    @property
    def robot_type(self) -> str:
        return "atlas"

    # Lifecycle
    def connect(self, timeout: float = 30.0) -> bool: ...
    def disconnect(self) -> None: ...

    # Motion: return a MotionOutcome (maxim.hardware.controller; truthy iff the move completed, with a kind and
    # reason when it did not), or a bool, which stays accepted in 1.x. Callers read either through as_outcome.
    def goto_target(self, target: MotionTarget) -> bool | MotionOutcome: ...
    def look_at_pixel(self, target: PixelTarget) -> bool | MotionOutcome: ...
    def get_current_pose(self) -> dict[str, float]: ...  # radians; include "body_yaw" if the body turns

    # Optional (non-abstract) overrides, #1499:
    # - read_body_yaw() -> float: the body yaw for planning a turn. The default reads get_current_pose()["body_yaw"]
    #   and refuses the turn (MotionRefused "reference") when it is missing or not finite; override it if you have
    #   a fresher source than your pose cache.
    # - stop_motion() -> None: refuse every new move until your next successful wake; a connect must NOT clear it (a
    #   soft reconnect can finish after the stop). The live teardown calls it after stopping the loop and closing the
    #   motor queue; the default does nothing.
    # - stop_token() -> object | None and wake_up_unless_stopped_since(token): a wake that refuses when a stop came
    #   after the token (the soft reconnect's and the wake word's). Defaults: no token, and a plain wake_up().
    # Inside goto_target / look_at_pixel, call maxim.hardware.controller.mark_motion_accepted() once your checks
    # pass, just before your first actuator command, and refuse (MotionOutcome kind "cancelled") without moving
    # when it returns False: a tool that stopped waiting cancelled the move. Without the call, a queued move is
    # only reported started when it completes, and a cancel cannot stop it; its pain start then runs after a
    # completed move and never after a failed one. Report a target that cannot be reached with kind "ik": it is
    # the one non-ok kind the spatial and bounds learners read.

    # Sleep / wake (same return contract)
    def wake_up(self) -> bool | MotionOutcome: ...
    def goto_sleep(self) -> bool | MotionOutcome: ...

    # Streams + recording (required by the ABC even when capabilities
    # don't advertise them — return None / no-op when unsupported)
    def get_audio_stream(self): ...
    def get_video_stream(self): ...
    def start_recording(self) -> bool: ...
    def stop_recording(self) -> bool: ...
```

`RobotController` declares 12 abstract methods total (lifecycle, motion, sleep/wake, streams, recording). All must be implemented for the subclass to instantiate; advertise the actual supported subset via the `RobotCapabilities` flag set you return from `connect()`.

### Reference

- ABC: [`src/maxim/hardware/controller.py`](../../src/maxim/hardware/controller.py)
- Registry: [`src/maxim/hardware/registry.py`](../../src/maxim/hardware/registry.py)
- Capabilities: [`src/maxim/hardware/capabilities.py`](../../src/maxim/hardware/capabilities.py)
- Full guide: [robot-setup.md](robot-setup.md)

---

## 2. Custom tools

**Stability:** stable. The `Tool` ABC, `register_tool`, and the `@tool` decorator are part of the 1.0 contract.

Tools are the action surface — anything the agent can do is exposed as a `Tool` subclass. `Tool.input_schema` accepts both the legacy custom format and JSONSchema (CC9 dual-format support); JSONSchema is the canonical format going forward.

### Minimal example — class-based

```python
from maxim.tools.base import Tool, ToolOutput
import maxim


class WeatherTool(Tool):
    name = "get_weather"
    description = "Get current weather for a city"
    # JSONSchema (preferred for new tools)
    input_schema = {
        "type": "object",
        "properties": {
            "city": {"type": "string", "description": "City name"},
        },
        "required": ["city"],
    }

    def execute(self, **kwargs) -> ToolOutput:
        city = kwargs["city"]
        # ... call your weather API ...
        return ToolOutput(success=True, output=f"Sunny in {city}, 72°F")


maxim.register_tool(WeatherTool())
maxim.run(model="mistral-7b")  # WeatherTool is now available to the agent
maxim.run(model="mistral-7b")  # ...and to this call too — registration persists
```

**Registration lifetime.** `register_tool` and `@tool` register **process-wide
and persistently**: the tool is injected into every agent registry built for the
rest of the process, matching this page's "available to all agents" contract.
Registering a tool whose `name` matches an existing registration replaces it, so
re-registering is idempotent rather than cumulative. Remove registrations with
`maxim.unregister_tool(name)` (returns `True` if one was removed) or
`maxim.clear_registered_tools()` (returns how many were removed); `maxim.list_registered_tools()` reports what will be injected next. All take
effect on the next `run()`/`imagine()`/`campaign()`, leaving in-flight agents
alone. Earlier builds registered silently one-shot: only the next registry build saw
the tool (D18).

### Minimal example — decorator

```python
import maxim


@maxim.tool
def get_weather(city: str) -> str:
    """Get current weather for a city."""
    return f"Sunny in {city}, 72°F"


maxim.run(model="mistral-7b")
```

The decorator infers `input_schema` from type hints and exports it as JSONSchema.

### Declaring what a tool can cause (optional)

A tool may declare its **effect**: everything it can cause, as a set of
`maxim.tools.base.Effect` flags (`READ`, `SELF_SCOPE`, `WRITE_LOCAL`, `NETWORK`,
`COMMS`, `ACTUATE`, `GOVERN`). Declare it in the class body
(`effect = Effect.READ | Effect.NETWORK`), or pass it to the verbs:
`@maxim.tool(effect=Effect.READ)` or `maxim.register_tool(tool, effect=Effect.READ)`.
Use one route per class: `register_tool(effect=)` declares the effect on the
tool's class, so it refuses a class that already declares one (every
`@maxim.tool` function tool does; pass `effect=` to the decorator instead).
A tool that declares nothing counts as `Effect.ALL`, and `run()` runs it exactly
as before. So does a class whose own `effect` attribute is not an `Effect` (with one
WARNING naming the class), or whose `effect` was reassigned after the class was
defined. Only an agent built with a narrower tool ceiling (the atonia gate, #1315)
refuses a tool whose effect exceeds it, and the refusal is logged.

A user tool that takes a built-in tool's name replaces it, as before, and now
logs a `tool_replaced` WARNING each time an agent is built.

### Reference

- ABC: [`src/maxim/tools/base.py`](../../src/maxim/tools/base.py)
- Registration verbs: [`src/maxim/api.py::register_tool`](../../src/maxim/api.py), [`src/maxim/api.py::tool`](../../src/maxim/api.py)
- Removal verbs: [`src/maxim/api.py::unregister_tool`](../../src/maxim/api.py), [`src/maxim/api.py::clear_registered_tools`](../../src/maxim/api.py)
- Schema export: `Tool.to_json_schema()` returns JSONSchema 2020-12 / MCP-compatible output
- Cancellation hook: `Tool.cancel()` is a non-abstract no-op on the ABC, reserved for 1.1+ MCP-subprocess and async-cancel work. No 1.0 dispatch path calls it; heavy tools (HTTP fetch, web search) override it to set a `threading.Event` for cooperative cancellation. See CLAUDE.md "Tool.cancel" invariant.
- Side-effects channel: [tool_side_effects.md](tool_side_effects.md)
- Full guide: [tools.md](tools.md)

---

## 3. Custom LLM backends

**Stability:** stable. The dispatch table and the backend-class shape are part of the 1.0 contract.

Backends bridge Maxim's lane router to a wire protocol (OpenAI-compatible REST, Anthropic SDK, self-hosted peer, etc.). Adding a new backend type is a one-line entry in `runtime/lane_backends.py::BACKEND_CLASSES`, plus a class that implements the same `complete_with_usage()` / `_stream_response` / `health_check()` surface as the two existing backends.

### Minimal example

```python
# my_package/my_backend.py
from maxim.models.language.types import (
    BackendError,
    BackendDown,
    BackendTimeout,
    BackendOverloaded,
)


class _MyBackend:
    """One HTTP call per complete_with_usage. No retry loops — the
    router handles failover via the typed BackendError subclasses.
    """

    def __init__(self, *, url: str, api_key: str | None, model: str) -> None:
        self._url = url
        self._api_key = api_key
        self._model = model

    def complete_with_usage(self, messages, **kwargs):
        # ... one HTTP call, raise typed BackendError on failure ...
        ...

    def health_check(self, *, enable_stage2: bool = False):
        ...

    @classmethod
    def for_url(cls, url: str, *, api_key: str | None = None, model: str = ""):
        # Concurrency-safe factory — store overrides on the instance,
        # never mutate os.environ.
        return cls(url=url, api_key=api_key, model=model)
```

```python
# In your package's __init__.py or a setup hook the user runs once.
# IMPORTANT: register BEFORE the first call to maxim.run() / maxim.imagine() /
# maxim.campaign() — backends are resolved during lane bootstrap, and a
# registration that runs after bootstrap won't affect the active session.
from maxim.runtime.lane_backends import BACKEND_CLASSES

BACKEND_CLASSES["my_backend"] = ("my_package.my_backend", "_MyBackend")
```

### Reference

- Dispatch table: [`src/maxim/runtime/lane_backends.py`](../../src/maxim/runtime/lane_backends.py) (`BACKEND_CLASSES`, `resolve_backend_class`)
- Reference implementations: [`src/maxim/models/language/openai_backend.py`](../../src/maxim/models/language/openai_backend.py), [`src/maxim/models/language/maxim_peer_backend.py`](../../src/maxim/models/language/maxim_peer_backend.py)
- Typed exceptions: [`src/maxim/models/language/types.py`](../../src/maxim/models/language/types.py) (`BackendError` and subclasses — extend rather than introduce parallel hierarchies)
- Router: [`src/maxim/models/language/router.py`](../../src/maxim/models/language/router.py)

**Invariants for new backends** (frozen at 1.0):

- `complete_with_usage()` makes **exactly one HTTP call**. No internal retry / backoff / gateway loops. Failover is the router's job.
- Failure raises a typed `BackendError` subclass — never bare `Exception`. The router branches on type in specific-before-general order.
- `for_url()` factories store overrides on the returned instance, never on `os.environ`.

---

## 4. Custom percept sources

**Stability:** stable. The `PerceptSource` protocol is part of the 1.0 contract.

A `PerceptSource` is anything that produces input to the agent — a robot's vision pipeline, a CLI prompt reader, a Mineflayer adapter, a recorded scenario file. The agent loop consumes percepts without knowing their origin.

### Minimal example

```python
from typing import Protocol  # for documentation
from maxim.simulation.sources import PerceptSource
from maxim.agents.bus import Percept
from maxim.agents.percept_factory import make_text_percept
from maxim.utils.input_source import InputSource


class StdinPerceptSource:
    """A PerceptSource that reads one line at a time from stdin."""

    @property
    def name(self) -> str:
        return "stdin"

    @property
    def capabilities(self) -> set[str]:
        return {"transcript"}

    def next_percept(self) -> Percept | None:
        try:
            line = input()
        except EOFError:
            self._exhausted = True
            return None
        # origin is required: a third-party source cannot claim a typed operator (#1729)
        return make_text_percept(text=line, sender="user", origin=InputSource.UNKNOWN)

    def is_exhausted(self) -> bool:
        return getattr(self, "_exhausted", False)
```

`PerceptSource` is `@runtime_checkable`, so Python's `isinstance()` works against it — duck typing is fine, no inheritance required.

A third-party source's words bind `InputSource.UNKNOWN` (only a `SimulationBridge`'s source and the sim orchestrator's own narrator are clean sims), so the voice-turn gate treats them like a voice turn: an action above the voice ceiling (a file write, a shell, a multi-step motion) needs a typed operator's confirmation (#1729).

### Reference

- Protocol: [`src/maxim/simulation/sources.py`](../../src/maxim/simulation/sources.py)
- `Percept` shape: [`src/maxim/agents/bus.py`](../../src/maxim/agents/bus.py)
- Factories: [`src/maxim/agents/percept_factory.py`](../../src/maxim/agents/percept_factory.py) (`make_text_percept`, `make_scene_percept`, `make_intero_percept`)
- Isolation rules: [`src/maxim/agents/percept_context.py`](../../src/maxim/agents/percept_context.py) docstring (no cross-agent intent, no oracle leakage)

---

## 5. Custom action sinks

**Stability:** stable. The `ActionSink` protocol is part of the 1.0 contract.

An `ActionSink` captures every tool execution (including FearAgent blocks). Used by the simulation runner for post-run validation and replay; can also be used by external integrations that want to observe what the agent did.

### Minimal example

```python
from maxim.simulation.sinks import ActionRecord, ActionSink


class JSONLogSink:
    """Append every action to a JSONL file."""

    def __init__(self, path: str) -> None:
        self._path = path
        self._actions: list[ActionRecord] = []

    def record(self, action: ActionRecord) -> None:
        import json
        self._actions.append(action)
        with open(self._path, "a") as f:
            f.write(json.dumps({
                "timestamp": action.timestamp,
                "tool_name": action.tool_name,
                "success": action.result_success,
                "blocked": action.blocked,
            }) + "\n")

    @property
    def actions(self) -> list[ActionRecord]:
        return list(self._actions)


# isinstance check confirms the protocol fit:
assert isinstance(JSONLogSink("/tmp/x.jsonl"), ActionSink)
```

### Reference

- Protocol + `ActionRecord` dataclass: [`src/maxim/simulation/sinks.py`](../../src/maxim/simulation/sinks.py)
- Built-in implementation: `RecordingSink` in the same module (bounded, lock-protected, supports compression of old records)

---

## 6. Bio-system bridges

**Stability:** experimental. The bus surfaces are stable; the well-known subscriber factories (`create_pain_memory_subscriber`, `create_pain_nac_subscriber`) and the `PainSignal.context` key set may grow.

Bio-system bridges subscribe to `PainBus` or `ReactionBus` and translate signals into learning updates, telemetry, or external side-effects (alerts, dashboards). Two buses coexist by design:

- **`PainBus`** — rich free-form context (`PainSignal.context: dict[str, Any]`) carrying cause-description metadata for NAc causal learning. Bio-internal publishers and subscribers.
- **`ReactionBus`** — strict typed isolation surface (`Reaction`, `ReactionContext`, `TraceSnapshot`). Generic typed pub/sub keyed by `ReactionKind = Literal["pain", "fear", "hunger", "surprise", "fatigue", "satiation"]`.

Anything subscribing to `PainBus` directly receives the full `signal.context`. Anything subscribing through `ReactionBus.subscribe(kind, callback)` sees only the typed view.

### Minimal example — telemetry subscriber

```python
from maxim.proprioception.pain_bus import PainBus
from maxim.proprioception.pain import PainSignal


def my_telemetry(signal: PainSignal) -> None:
    """Forward every PainSignal to your dashboard."""
    payload = {
        "type": signal.pain_type,
        "intensity": signal.intensity,
        "source": signal.context.get("source"),
        "entity": signal.context.get("entity"),
    }
    # ... POST payload to your collector ...


# Subscribe to a PainBus you've constructed (e.g., obtained from
# build_bio_stack(...).pain_bus):
pain_bus.subscribe(my_telemetry)
```

### Minimal example — typed reaction subscriber

```python
from maxim.reactions.bus import ReactionBus
from maxim.reactions.types import Reaction


def on_fear(reaction: Reaction) -> None:
    print(f"fear from {reaction.context.source}: intensity={reaction.intensity}")


reaction_bus.subscribe("fear", on_fear)
```

### Reference

- `PainBus`: [`src/maxim/proprioception/pain_bus.py`](../../src/maxim/proprioception/pain_bus.py)
- Canonical PainBus constructor: `build_pain_bus(*, hippocampus, nac, ...)` in the same module
- `ReactionBus`: [`src/maxim/reactions/bus.py`](../../src/maxim/reactions/bus.py) (`build_reaction_bus`)
- `Reaction` types and isolation rules: [`src/maxim/reactions/types.py`](../../src/maxim/reactions/types.py) docstring
- Built-in subscriber factories: `create_pain_memory_subscriber`, `create_pain_nac_subscriber` in `pain_bus.py`

**Why experimental:** the rich-context key set on `PainSignal.context` is bio-pipeline-internal and may grow as new failure modes are wired. Subscribers should defensively use `signal.context.get(key)` rather than indexing — keys present today are not guaranteed to be present forever, and new keys may appear.

---

## 7. Event subscriptions

**Stability:** experimental. The event names are stable; the payload dataclass field sets may grow.

`maxim.on(event_name, callback)` is a high-level subscription API for users who want to observe agent activity without touching bus internals. Returns an `EventHandle` with `unsubscribe()`.

### Supported events

| Event name | Payload type | Stability |
|---|---|---|
| `"tool_call"` | `ToolCallEvent` | experimental |
| `"memory_capture"` | `MemoryCaptureEvent` | experimental |
| `"pain_signal"` | `PainSignalEvent` | experimental |
| `"prompt"` | `PromptEvent` | experimental |

### Minimal example

```python
import maxim


def log_tool(event):
    print(f"{event.tool_name}({event.params}) -> success={event.success}")


handle = maxim.on("tool_call", log_tool)
maxim.run(model="mistral-7b")
handle.unsubscribe()
```

### Reference

- API: [`src/maxim/api.py::on`](../../src/maxim/api.py)
- Payload dataclasses: `ToolCallEvent`, `MemoryCaptureEvent`, `PainSignalEvent`, `PromptEvent` in the same file

---

## 8. Custom personas (REMOVED)

**Stability:** ⛔ **REMOVED in 1.1** (deprecated in 0.9). The persona system was
hard-deleted per
[`docs/plans/archive/persona_cleanup_and_mode_transition.md`](../plans/archive/persona_cleanup_and_mode_transition.md)
Stages 3-5 (Option A):

- `maxim.register_persona(...)` now **raises `RuntimeError`** — the promised
  1.1 behavior. The symbol survives one cycle so old code fails loudly with a
  pointer instead of an `AttributeError`; it is dropped entirely in 1.2.
- The `--persona` / `--sim-persona` CLI flags are gone. `--sim-mode` is the
  flow-shape label recorded in reports/logs.
- `simulation/personas.py` was deleted. The audit finding stands as the
  rationale: registered personas never shaped orchestrator behavior — the
  `context_prompt` was never injected anywhere; the registry was label-only.
- `imagine(persona=...)` is a deprecated alias for `imagine(mode=...)`
  (warns, dropped in 1.2).

Behavioral disposition is bio-emergent (learned through Hippocampus / NAc /
ATL experience), not prompt-injected — see
`docs/plans/deferred/bio_emergent_persona_foundations.md`. NPC
`persona_prompt:` fields in campaign YAMLs are a **separate concept**
(narrative metadata for individual characters) and are unaffected.

---

## What is **not** an extension point

These are explicitly **internal** in 1.0 — extending against them is unsupported and will break:

- Direct subclassing of `Hippocampus`, `NAc`, `ATL`, `SCN`, `EC`, `AngularGyrus`, `EpisodicMemory`. Wire your behavior through `register_tool` + bus subscribers instead.
- Direct calls into `runtime/agent_loop.py` or `runtime/loop_controller.py` internals. Use `maxim.run()` / `maxim.imagine()` / `maxim.campaign()` from `api.py`.
- The `_*` prefix on a module or attribute. Underscore = internal.
- `runtime/bootstrap.py::build_executor` and the other `build_*` constructors. Use the public `api.py` verbs unless you're contributing to Maxim itself.

If you have a use case that needs one of these, open an issue — we'd rather promote a surface to "stable" than have third parties pin against internals.

## Stability promise summary

- **Stable** surfaces will not break in 1.x without a deprecation cycle.
- **Experimental** surfaces may break in 1.x. The experimental tag also appears in the docstring header of the relevant API.
- Anything not on this page may break at any time.
