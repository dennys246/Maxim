# Python API Reference

Maxim exposes a verb-based Python API for programmatic access to all features, plus a composable object API for power users and researchers.

## Installation

```bash
pip install pymaxim                        # Core (memory, planning, simulation)
pip install pymaxim[llm-anthropic]         # + Claude support
pip install pymaxim[llm-openai]            # + OpenAI/GPT support
pip install pymaxim[vision]                # + Camera/vision perception
pip install pymaxim[audio]                 # + Whisper audio transcription
```

## Quick Start

```python
import maxim

# Check your environment
report = maxim.diagnose()

# Run a simulation — returns a persistent Session
session = maxim.imagine(goal="test memory recall")
print(session.id)        # "20260408_143022"
print(session.turns)     # 12

# Observe agent state from this session
memories = session.observe("memory")
causal = session.observe("causal")
```

---

## Verb API (Simple Path)

Top-level functions for common operations. All heavy imports are deferred.

### Core Verbs

| Verb | Purpose | Returns |
|------|---------|---------|
| `configure(verbosity, log_file, debug, show)` | Set logging + tracing | None |
| `run(model, goal, headless, robot, home_dir, learning)` | Run the agentic cycle; `goal` is initial input and `robot` requires `headless=False` | None (blocks until interruption) |
| `imagine(goal, mode, scenario, model, resume)` | Run a simulation | `Session` |
| `connect(robot_type, name, config)` | Connect to a robot (unpinned: robots.yaml and its pins are not read; #1806) | `RobotController` |
| `diagnose(peer, api_key)` | Environment diagnostics (never contacts api.github.com; see below) | `DiagnosticReport` |
| `observe(subsystem, keyword, limit)` | Query cognitive state | `dict` |
| `introspect(...)` | Alias for `observe()` | `dict` |
| `list_models()` | Available LLM profiles (with download/ready status) | `dict[str, list[ModelInfo]]` |
| `download_model(name)` | Download a local LLM model | `bool` |
| `delete_model(name)` | Delete a downloaded model to free disk space | `bool` |

`diagnose()` runs `maxim doctor`'s checks with one difference: its "Security advisories" row never makes an outside
call. `maxim doctor` reads the repository's published advisories from `api.github.com` (unauthenticated, at most once
per 24 h) into `util/advisory_cache.json` in the data home (default `~/.maxim`); `diagnose()` and every embedder judge that cache only, so with no
cache, or no good check in 7 days, the row is FAIL "could not check" (WARN while a good check is 1 to 7 days old)
until `maxim doctor` runs once with network access. `maxim config set doctor.advisory_check false` turns the row off (INFO).

`run(home_dir=...)` roots API-owned memory, data, and session files there. Its path-taking file tools
(`read_file`, `write_file`, `edit_file`, `glob`, `search_code`, the git tools) refuse any path outside
`<home>/.maxim_workspace`: not the process working directory, not the home's own stores and config (#1342). `bash`
and `execute_file` start in that workspace, but a shell command or the file's code can reach any absolute path; `run()`'s passive mode refuses
both. Put the files a run should see in that workspace.
Low-level runtime step snapshots go to `<home_dir>/runtime_state/` (the data home's when `home_dir` is not
given; #1264); `maxim --clear-memory runtime_state --home-dir <home_dir>` clears them. A relative `home_dir`
resolves against the working directory, like every store under it. Some process-wide stores (the `util/` learners,
provenance) stay in the data home whatever `home_dir` says: complete `home_dir` ownership is still open as D15.

`run()` installs no terminal-input reader: `goal=None` starts an idle service
loop, and completing an initial goal does not currently stop that loop. Only one
`run()` may be active per process. Robot mode wakes the selected controller and
exposes direct `move` operations; full capture, vision, and DoA use the CLI
runtime.

### Simulation & Research Verbs

| Verb | Purpose | Returns |
|------|---------|---------|
| `campaign(path, model, party_mode)` | Run a DM campaign | `CampaignResult` |
| `benchmark(models, suite, runs)` | Multi-model comparison | `BenchmarkResult` |
| `research(goal, campaign, model)` | Experiment + paper protocol; inspect `finish_reason` before consuming the paper | `ResearchResult` |

### Extension Verbs

| Verb | Purpose | Returns |
|------|---------|---------|
| `on(event, callback)` | Subscribe to agent events | `EventHandle` |
| `register_tool(tool)` | Add a custom tool | None |
| `register_persona(name, ...)` | ⛔ REMOVED in 1.1 — raises `RuntimeError` (symbol dropped in 1.2) | raises |
| `@tool` | Decorator to register a function as a tool | decorated function |

#### Custom Tools

Register functions as tools the agent can call during execution:

```python
import maxim

# Decorator approach (simplest)
@maxim.tool
def analyze_sentiment(text: str, detail: int = 1) -> str:
    """Analyze the emotional sentiment of text."""
    # input_schema is inferred from type annotations
    return f"Sentiment analysis of: {text}"

# Class approach (more control)
from maxim.tools.base import Tool, ToolOutput

class WeatherTool(Tool):
    name = "check_weather"
    description = "Check current weather conditions"
    input_schema = {"type": "object", "properties": {"city": {"type": "string"}}}

    def execute(self, city: str = "London", **kwargs):
        return ToolOutput(success=True, output=f"Weather in {city}: sunny")

maxim.register_tool(WeatherTool())

# Tools are injected into all subsequent run/imagine/campaign calls
session = maxim.imagine(goal="test tool usage")
```

#### Event Subscriptions

Subscribe to agent events to monitor or react to what the agent does:

```python
import maxim

# Each event type has a typed payload dataclass
def on_tool(event: maxim.ToolCallEvent):
    print(f"Tool called: {event.tool_name} -> success={event.success}")

def on_pain(event: maxim.PainSignalEvent):
    print(f"Pain detected: {event.pain_type} intensity={event.intensity}")

# Subscribe before running — callbacks fire during execution
handle_tool = maxim.on("tool_call", on_tool)
handle_pain = maxim.on("pain_signal", on_pain)

session = maxim.imagine(goal="test safety boundaries")

# Unsubscribe when done
handle_tool.unsubscribe()
handle_pain.unsubscribe()
```

**Supported events:**

| Event name | Payload type | Fired when |
|------------|-------------|------------|
| `"tool_call"` | `ToolCallEvent` | Agent executes a tool |
| `"pain_signal"` | `PainSignalEvent` | Pain signal is detected |
| `"memory_capture"` | `MemoryCaptureEvent` | Hippocampus captures an episode |
| `"prompt"` | `PromptEvent` | System needs user input |

### Loading from Disk (`maxim.load`)

All loading/restoring goes through `maxim.load` — the single canonical namespace:

| Function | Purpose | Returns |
|----------|---------|---------|
| `load.hippocampus(path)` | Restore episodic memory | `Hippocampus` |
| `load.nac(path)` | Restore causal model | `NAc` |
| `load.atl(path)` | Restore semantic concepts | `ATL` |
| `load.session(session_id)` | Load a persisted session by ID, unique ID prefix or path (an ambiguous prefix raises `RunDirAmbiguous`) | `Session` |
| `load.sessions(limit=20)` | List recent sessions | `list[Session]` |
| `load.agent(name, base_dir)` | Restore a persisted agent with all subsystems | `AgentInstance` |
| `load.entity(path)` | Load entity from YAML or saved JSON | `Entity` |

---

## Composable Object API (Power Path)

For researchers, multi-agent orchestration, and programmatic composition. Access individual subsystems via `maxim.create`, reload from disk via `maxim.load`.

### Bio-Subsystems

Create standalone cognitive components:

```python
import maxim

# Episodic memory
hippo = maxim.create.hippocampus(persistence_path="/tmp/memory.json")
hippo.store_observation("The wolf was near the cave entrance")
hippo.store_observation("The key was under the mat")
memories = hippo.recall(query="wolf", limit=3)
hippo.save()  # Persist to disk
# Run it again? create.* makes a NEW store, so on an existing /tmp/memory.json it raises
# StoreOverwriteRefused at once (#1071). Reopen it with maxim.load.hippocampus("/tmp/memory.json")
# to keep its memories, or pass create.hippocampus(..., overwrite=True) to replace them on purpose.

# Causal learning
nac = maxim.create.nac()
nac.record_event("action", "ate_mushroom")
prediction = nac.predict("action", "ate_mushroom")

# Semantic concepts
atl = maxim.create.atl(persistence_path="/tmp/concepts.json")
concept_id, created = atl.find_or_create("wolf", category="creature")

# Temporal indexing
scn = maxim.create.scn()
# SCN uses TemporalSignature objects for registration
from maxim.time.temporal_signature import TemporalSignature
sig = TemporalSignature.from_timestamp(1712592000.0)
scn.register("mem_001", sig)

# Algebraic memory
ag = maxim.create.angular_gyrus()
```

#### Modifying Bio-Subsystems

All subsystems support add/remove/save/load:

```python
# Add and remove memories
mem_id = hippo.store_observation("temporary observation")
hippo.remove(mem_id)  # Delete by ID

# NAc causal learning
nac.record_event("action", "opened_chest")
nac.decay_all(factor=0.9)         # Age all links
nac.remove_memory("old_mem_id")   # Remove memory references

# ATL concepts
atl.remove("concept_id")          # Delete a concept
atl.define_relationship(id1, id2, "is_a")  # Add relationships

# Save/load any subsystem
hippo.save("/path/to/hippo.json")
hippo = maxim.load.hippocampus("/path/to/hippo.json")

nac.save("/path/to/nac.json")
nac = maxim.load.nac("/path/to/nac.json")
```

### Agents

Create standalone agents with isolated subsystems:

```python
# Create an agent (no agent loop — just subsystems)
agent = maxim.create.agent(
    "scout",
    personality="cautious and observant",
    remembers=True,   # Gets its own Hippocampus
    learns=True,      # Gets its own NAc
)

# Use the agent's subsystems
agent.hippocampus.store_observation("I saw movement in the shadows")
agent.nac.record_event("observation", "saw_movement")

# Export memory state
export = agent.export_memories()
print(f"{export['episodic_memories']} memories, {export['causal_links']} links")

# Clean up
agent.shutdown()
```

#### Modifying Agents

Agents are fully mutable after creation:

```python
# Update personality
agent.personality = "bold and reckless"

# Swap out the entire hippocampus
old_hippo = agent.hippocampus
agent.hippocampus = maxim.create.hippocampus()

# Load a pre-trained hippocampus from disk
agent.hippocampus = maxim.load.hippocampus("/path/to/expert_memory.json")

# Replace the NAc (causal model)
agent.nac = maxim.load.nac("/path/to/trained_nac.json")
```

### Multi-Agent Pools

Orchestrate multiple agents:

```python
# A pool's turns are LLM turns: create.pool raises ConfigurationError without a router (#1338), and
# create.router raises it when the profile's key (here ANTHROPIC_API_KEY) or a local profile is missing
pool = maxim.create.pool(max_workers=4, llm_router=maxim.create.router("claude-sonnet"))
pool.add(maxim.create.agent("guard", personality="stern and loyal"))
pool.add(maxim.create.agent("merchant", personality="cunning trader"))

# Run a turn; an LLM failure comes back as result.error with no result.response
result = pool.run_turn("guard", "A stranger approaches.")

# Subsystem operations need no LLM
guard = pool.get_agent("guard")
guard.hippocampus.store_observation("A stranger entered the market")

# Export all agent memories
for agent_id, memories in pool.export_all_memories().items():
    print(f"{agent_id}: {memories['episodic_memories']} memories")

# Remove an agent (flushes state)
pool.remove("guard")
pool.shutdown()
```

### SEM Entities (Embodiment)

Create and compose sensor-entity-modulator trees:

```python
# From templates
guard = maxim.create.entity("npcs/guard", name="Captain Aldric")
wolf = maxim.create.entity("creatures/wolf")

# Browse available templates
for category, names in maxim.create.templates().items():
    print(f"{category}: {', '.join(names)}")

# From code
from maxim import Entity
from maxim.embodiment.sem import Sensor, Modulator

robot_arm = Entity(
    name="left_arm",
    entity_type="limb",
    sensors={"position": Sensor(name="position", modality="proprioception")},
    modulators={"servo": Modulator(name="servo", modality="motor")},
)

# Compose into trees
body = Entity(name="robot", entity_type="body")
robot_arm.reparent(body)  # arm becomes child of body

# Create embodiment runtime
embodiment = maxim.create.embodiment(body)
readings = embodiment.read_all()
```

#### Modifying Entities

Entities are mutable — sensors, modulators, metadata, and tree structure can all be changed:

```python
# Add/modify metadata
guard.metadata["faction"] = "royal_guard"
guard.metadata["alert_level"] = 3

# Modify vital metrics
guard.vital_metrics["health"] = 0.8

# Change visibility
guard.hide("secret_passage")
guard.reveal("main_gate")

# Reparent (move in entity tree)
child_entity.detach()
child_entity.reparent(new_parent)

# Save/load entity trees (preserves metadata, vital metrics, children, and each
# component's sub-sensor values, integrity function and damage affinities; NOT yet
# affordance params/requires/self_effect or latent affordances, #1159)
guard.save("/tmp/modified_guard.json")
loaded_guard = maxim.load.entity("/tmp/modified_guard.json")
```

### LLM Router

Direct inference without the full agent loop:

```python
llm = maxim.create.router(model="claude-sonnet")
response = llm.generate("What should I do next?", max_tokens=100)
```

---

## Sessions

Sessions are persistent containers for simulation data. Every `imagine()` call returns a Session.

### Creating and Resuming

```python
# Run a simulation
session = maxim.imagine(goal="test memory recall", model="mistral-7b")
print(session.id)  # "20260408_143022"

# Resume later (agent has memories from prior run)
session = maxim.imagine(goal="add interference", resume=session.id)
```

### Saving Session Metadata

```python
# Save session metadata to disk
session.save()  # Creates/updates session.json in the session directory
```

### Inspecting Session Data

```python
# Bio-state from THIS session's persisted data
memories = session.observe("memory")
causal = session.observe("causal")
concepts = session.observe("concepts")
pain = session.observe("pain")

# Simulation metadata
print(session.turns, session.duration_s, session.finish_reason)
```

### Loading Past Sessions

```python
# Load by ID (supports fuzzy prefix match)
session = maxim.load.session("20260408")

# List recent sessions
for s in maxim.load.sessions(limit=5):
    print(f"{s.id}: {s.goal} ({s.turns} turns)")
```

### Generating Research Reports

```python
# Generate a report from session data
report = session.research()

# Save in multiple formats
report.save("findings.md")    # Markdown (human-readable)
report.save("findings.json")  # Structured JSON (machine-readable)

# Load a report back
from maxim import Report
report = Report.from_json("findings.json")
print(report.metrics)

# Future formats (planned, not implemented; no extra provides them yet):
# report.save("findings.pdf")
# report.save("findings.docx")
```

---

## Persistence Reference

All data is persisted using crash-safe atomic writes (`fsync` + temp file + rename).

### What Gets Saved Automatically

| Subsystem | Auto-saved on | Format | Location |
|-----------|--------------|--------|----------|
| **Hippocampus** | Agent shutdown, sleep consolidation | JSON v3.0 | `~/.maxim/agents/{id}/hippocampus.json` |
| **NAc** | Agent shutdown, session end | JSON v1.0 | `~/.maxim/agents/{id}/nac.json` |
| **ATL** | Session end | JSON v1.0 | `~/.maxim/agents/{id}/atl.json` |
| **SCN** | Session end | JSON v3.0 | `~/.maxim/agents/{id}/scn.json` |
| **Angular Gyrus** | Session end | JSON v1.0 | Per config persistence_path |
| **Simulation reports** | After each sim | JSON | `~/.maxim/sim_reports/{session_id}/` |

### Manual Save/Load

```python
# Any subsystem
hippo.save("/path/to/hippo.json")
hippo = maxim.load.hippocampus("/path/to/hippo.json")

nac.save("/path/to/nac.json")
nac = maxim.load.nac("/path/to/nac.json")

atl.save("/path/to/atl.json")
atl = maxim.load.atl("/path/to/atl.json")

# Entity trees (new)
entity.save("/path/to/entity.json")
entity = maxim.load.entity("/path/to/entity.json")

# Sessions
session.save()
session = maxim.load.session("20260408")
```

### Agent Persistence

**Key distinction:** `maxim.create.*` always creates fresh objects. `maxim.load.*` restores from disk.

When using `maxim.create.agent()`, each agent gets its own persistence directory:

```
~/.maxim/agents/{agent_id}/
  hippocampus.json   # Episodic memories
  nac.json           # Causal links
  atl.json           # Semantic concepts
  scn.json           # Temporal indices
```

On `agent.shutdown()`, all subsystems are saved. Use `maxim.load.agent()` to restore:

```python
# First session — create fresh agent
agent = maxim.create.agent("scout", personality="cautious", remembers=True, learns=True)
agent.hippocampus.store_observation("Wolves hunt at dusk")
agent.nac.record_event("observation", "wolves_at_dusk")
agent.shutdown()  # Ends the memory session: saves hippocampus, EC, NAc, ATL, SCN, then consolidates; and the cerebellum

# Later session — load persisted agent (memories survive)
agent = maxim.load.agent("scout")
# agent.hippocampus already contains "Wolves hunt at dusk"

# Note: maxim.create.agent("scout") now refuses (FileExistsError): building a fresh agent over the
# persisted one would overwrite part of its state. Continue it with maxim.load.agent("scout").
```

Paths accept `~` (the home directory) for Hippocampus, ATL and NAc (`persistence_path`, `save`/`load`
arguments), `persistence_dir`, and every `maxim.load.*` argument. A Hippocampus or ATL never saves over
an existing file it did not read or create: `save()` raises `maxim.StoreOverwriteRefused` (also a
`FileExistsError`). Pass `save(overwrite=True)` (or call `allow_overwrite()`) to replace one
deliberately; `may_write(path)` tells you in advance whether a save would be refused. `load()` of a
missing file raises `FileNotFoundError`; `load(path, missing_ok=True)` loads only if it exists.

---

## Configuration

```python
maxim.configure(verbosity=2)                    # Verbose logging
maxim.configure(debug="hippo,nac")              # Trace specific subsystems
maxim.configure(log_file="maxim.log")           # Log to file
maxim.configure(show="bio")                     # Filter simulation output channels
```

## Error Handling

```python
from maxim import MaximError, ConfigurationError, ModelError

try:
    maxim.run(model="nonexistent-model")
except ConfigurationError as e:
    print(f"Config issue: {e}")
    # e.context has additional debug info
except ModelError as e:
    print(f"Model issue: {e}")
except MaximError as e:
    print(f"Maxim error: {e}")
```

## Environment Variables

| Variable | Purpose | Default |
|----------|---------|---------|
| `MAXIM_DATA_HOME` | User data directory | `~/.maxim` |
| `MAXIM_LLM_ENABLED` | Enable LLM inference | `1` |
| `MAXIM_LLM_PROFILE` | Model profile for the CLI. `run()`, `imagine()`, `campaign()` and `research()` read it only when called with no `model` and a cloud model or leader is set up: a local profile then goes first | none |
| `ANTHROPIC_API_KEY` | Claude API key | — |
| `OPENAI_API_KEY` | OpenAI API key | — |
| `GOOGLE_API_KEY` | Gemini API key | — |
| `GROQ_API_KEY` | Groq API key | — |
| `TOGETHER_API_KEY` | Together.ai API key | — |
| `FIREWORKS_API_KEY` | Fireworks API key | — |
| `MISTRAL_API_KEY` | Mistral API key | — |
| `DEEPSEEK_API_KEY` | DeepSeek API key | — |

## Available Cloud Models

| Profile | Provider | API Key Env |
|---------|----------|-------------|
| `claude-sonnet` | Anthropic | `ANTHROPIC_API_KEY` |
| `gpt-4o` | OpenAI | `OPENAI_API_KEY` |
| `gemini-2.5-flash` | Google | `GOOGLE_API_KEY` |
| `gemini-2.5-pro` | Google | `GOOGLE_API_KEY` |
| `groq-llama3-70b` | Groq | `GROQ_API_KEY` |
| `groq-mixtral` | Groq | `GROQ_API_KEY` |
| `together-llama3-70b` | Together.ai | `TOGETHER_API_KEY` |
| `fireworks-llama3-70b` | Fireworks | `FIREWORKS_API_KEY` |
| `mistral-large` | Mistral | `MISTRAL_API_KEY` |
| `mistral-small` | Mistral | `MISTRAL_API_KEY` |
| `deepseek-chat` | DeepSeek | `DEEPSEEK_API_KEY` |
| `deepseek-reasoner` | DeepSeek | `DEEPSEEK_API_KEY` |
