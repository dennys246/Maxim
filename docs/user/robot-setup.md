# Robot Setup

## Overview

Maxim is **robot-agnostic** at every layer above `src/maxim/hardware/`. The agent loop, default network, planning, memory, and SEM (Sensor-Entity-Modulator) systems all consume an abstract `RobotController` interface — they have no SDK assumptions. Reachy Mini is the reference implementation that ships in-tree, but adding Atlas, Spot, a custom drone, or a fully simulated robot is a 3-step plugin process (see [Adding a New Robot](#adding-a-new-robot) below).

This page covers Reachy Mini setup in detail. The same principles (controller class + tool registration + optional SEM template) apply to any robot.

## Reachy Mini Setup

Maxim connects to Reachy Mini over your local network using Zenoh peer discovery. The robot runs a daemon that Maxim communicates with.

## Requirements
- Reachy Mini on the same LAN or Wi-Fi network as your computer
- SSH access to the robot (default user: pollen)
- Pollen Robotics SDK installed (link: https://github.com/pollen-robotics/reachy_mini/blob/develop/docs/SDK/installation.md)

## Starting the Robot Daemon

SSH into your Reachy:
```bash
ssh pollen@<REACHY_IP>
```

On current images (daemon >= 1.5) the stock systemd service already runs
`--wireless-version` and binds the network — no manual daemon start needed.
(The old recipe — `systemctl stop reachy-mini-daemon` + manual
`--no-localhost-only` start — was a zenoh-era (SDK <= 1.4.x) workaround.)

The daemon runs on:
- Port 8000 (FastAPI + WebSocket `/ws/sdk`) — SDK control, REST API, dashboard
- Port 8443 (WebRTC signaling) — video/audio streaming only

Full setup + troubleshooting: [docs/embodiment/reachy_mini/](../embodiment/reachy_mini/README.md).

## Connecting Maxim

```bash
# Default (auto-discovers "reachy_mini" on network)
maxim --mode agentic

# Custom robot name
maxim --robot-name my_reachy

# Increase connection timeout
maxim --timeout 60

# Exactly one robots.yaml entry, or a refusal (experimental; #1806)
maxim --device rosie
```

### Choosing the robot

- `--device <name>` (or `MAXIM_DEVICE=<name>` when no robot flag is typed) connects the robots.yaml entry named
  exactly `<name>`. It never falls back to the primary, and it refuses (exit 2, with a fix hint) when no entry has
  that name. An entry without `hardware_id:` also needs `--unpinned`. `--device` together with
  `--robot`/`--robot-name` is refused.
- `--robot-name`/`--robot`, `MAXIM_ROBOT_NAME` and no name at all work as before: an entry with that id, else the one
  primary (or the only) entry.
- **Once any entry is pinned** (has `hardware_id:`), a run that does not land on a pinned entry is refused unless you
  type `--unpinned`. That covers a name matching no entry, an unpinned entry, and no name with no primary. A
  robots.yaml with no pinned entry is unaffected.
- Typed flags always beat environment variables, and the startup log names the source that chose the robot.
- A robot chosen by `--device`/`MAXIM_DEVICE`, or any robot once an entry is pinned, never falls back to headless
  mode: if it does not connect, the run ends (exit 2). Only a plain run with no pinned entry keeps running headless.

### `robots.yaml` entries

Robots are declared in `<data home>/robots.yaml` (`~/.maxim/robots.yaml` unless `MAXIM_DATA_HOME` is set). Each
entry may use only these keys: `type`, `primary`, `config`, `kind`, `hardware_id`, `hostname` and `launch`. Any
other key, or a mistyped value, stops the run with an error naming the entry; nothing is silently dropped.

- `primary:` is an unquoted `true` or `false`, and at most one entry is primary.
- For a networked Reachy (any `connection_mode` except `localhost_only`, or a `tunnel: true` entry), use
  `media_backend: default` (WebRTC from the robot) or `no_media`. `local` and its aliases read *this* machine's
  camera and microphones, so they are refused there. They are meant only for Maxim running on the robot itself.
  A `tunnel: true` entry dials the tunnel in `network` mode. Unpinned, it runs with `no_media` (with a warning):
  no camera and no robot microphone, and speech plays on this machine's speakers, because the SSH tunnel carries
  only the control port. A pinned tunnel keeps its media when the robot's `wlan_ip` checks out (below). Maxim
  starts that tunnel itself, and refuses when `localhost:8000` is already in use, so a tunnel you started by hand
  goes with `tunnel: false, connection_mode: localhost_only` instead. An
  unpinned hand-run SSH tunnel written as `localhost_only` still looks like Maxim running on the robot; pin the
  entry (below) and Maxim tells the two apart.
- `hardware_id:` is the robot's identity pin (16 lowercase hex characters, from its daemon's
  `/api/daemon/status`). `maxim device add <name> <host>` reads it over REST at that address and writes the
  entry for you; after an audio-board swap, `maxim device repin <name>` saves the new one once you confirm it. `add` saves the
  verified IP as `host:`. If DHCP later moves the robot, `maxim device relocate <name>` finds it again: it browses
  the network and offers only an address whose daemon reports the entry's id over REST. `maxim device repin <name>
  <new-ip>` points the entry at an address you give (it reads and shows the id there first). Without a host,
  `maxim device add <name>` lists the robots `maxim discover` finds whose id it could read, and you pick one.
  Discovery shows what robots advertise, which any device on the network can fake: only the REST read decides.
  A pinned entry connects **only** to the robot it pins:
  - The daemon must report that `hardware_id` and the hardware backend (not a simulator), both over REST and on
    the SDK session that carries the motion commands. A different robot, a simulator, or two daemons answering
    for one address stop the run (exit 2) with a fix hint. Check your network or DHCP first.
  - A pinned connect is refused when the SDK would reach the robot through a proxy. Add the robot's address to
    `NO_PROXY` (and `no_proxy`), or `127.0.0.1` for a tunnel entry; the refusal names it.
  - The camera is used only when its stream provably comes from the pinned robot: Maxim runs on the robot itself
    (its local hardware id equals the pin), or the daemon's `wlan_ip` is the address Maxim dialled, or a check at
    that `wlan_ip` finds the same pinned robot (a wired link, Tailscale, or a tunnel entry). With no `wlan_ip`, or
    with any proxy configured (even one `NO_PROXY` exempts), the connect uses `no_media` for that run and warns,
    which releases the camera for every client of that robot until `POST http://<robot>:8000/api/media/acquire`.
  - If the robot answers as a different one during a run, or a reconnect shows the camera no longer comes from it,
    the run stops its motion and ends (exit 2); it never reconnects to the other robot, and never continues blind.
    A dropped connection, including one at the robot's `wlan_ip`, is retried first.
  - A pinned entry is looked for only at its `host:`, else its `hostname:` (a name re-resolved at each connect).
    With neither, it is refused; its daemon name never chooses where Maxim looks for it.
  - If a reconnect connects but comes back without the camera or microphone stream the run had, the run ends
    (exit 2) rather than continue without it.
  - `hardware_id: unpinned`, or no line, connects as before (but see "Choosing the robot" once another entry is
    pinned).

## Headless Mode (No Robot)
Maxim works without a robot connected. The agent runtime, LLM, planning, and coding tools all work headless. Robot-specific tools (MoveTool, TrackTargetTool) return stub responses.

```bash
maxim --mode agentic --language-model mistral-7b
```

## Running Diagnostics

`maxim device list` shows the robots.yaml entries and which ones are pinned. `maxim device check [<name>]` diagnoses one entry, or all of them, with the same rows as `maxim doctor` (name resolution, TCP :8000, daemon status, identity, era, state, proxy; a pinned robot is also tried at its last verified address) without moving the robot. A `tunnel:` or `localhost_only` entry is reported as checked at connect. `maxim connect <name>` makes an entry the primary robot after checking it over REST, and `maxim device add`/`rename`/`forget`/`repin`/`relocate` edit the registry. `maxim discover` lists the robots advertised on this network (unverified). All of these are experimental ([cli-reference.md](cli-reference.md)).

```bash
# Built-in diagnostic tool
maxim-diagnostics --host <REACHY_IP>

# Or the script directly
python scripts/check_reachy_connection.py --host <REACHY_IP>
```

Diagnostics check:
- Network connectivity
- Zenoh peer discovery
- WebRTC video stream
- Joint state reading
- Motor control

## Network Troubleshooting

| Issue | Cause | Solution |
|-------|-------|----------|
| Can't find robot | Wrong network | Ensure same LAN/Wi-Fi |
| Port 8000 refused | Daemon not running / not ready | `ssh pollen@<ip>` → `systemctl status reachy-mini-daemon`; `curl http://<ip>:8000/api/daemon/status` |
| Everything unreachable (macOS) | Local Network permission | System Settings → Privacy & Security → Local Network |
| Connection timeout | Firewall | Check firewall allows ports 8000, 8443 |
| Intermittent drops | Wi-Fi instability | Use wired ethernet if possible |
| Robot can't reach the leader: `refused: '<name>.local' resolves to a public address (cleartext HTTP is allowed only to a private network)` | On an IPv6 network, `<name>.local` can resolve to the leader's global IPv6 address, and a plain `http://` leader URL may only reach a private address (#921, by design) | Give the robot the leader's private IPv4 address (`http://192.168.x.y:8099`), or an `https://` URL |

## RTSP Bridge (removed)
The RTSP bridge for external video streaming was removed in the 1.0 cleanup (`tools/rtsp_bridge.py`), and its
leftover launcher `scripts/rtsp_bridge.py`, which could no longer run, was deleted in #1436. Reviving it is tracked in
[docs/plans/deferred/reachy_orient_live.md](../plans/deferred/reachy_orient_live.md).

---

## Adding a New Robot

Reachy Mini was the first robot Maxim supported, but the architecture was always designed to host more. The hardware abstraction lives in [`src/maxim/hardware/`](../../src/maxim/hardware/) and the integration points are intentionally narrow:

### What's robot-agnostic (no changes needed for new robots)

- **`embodiment/`** — the SEM protocol (Sensor / Entity / Modulator) is pure abstraction. Sensors return readings, modulators expose affordances, entities compose into trees. No SDK assumptions.
- **`runtime/`, `agents/`, `memory/`, `default_network/`, `planning/`** — these consume the abstract `RobotController` interface and the SEM graph. They never reach into hardware specifics.
- **`hardware/controller.py::RobotController`** — abstract base class. Implement it for your SDK.
- **`hardware/registry.py::RobotRegistry`** — singleton that auto-discovers plugins via the `maxim.robots` entry-point group.
- **`hardware/capabilities.py`** — `RobotCapabilities` exposes generic flags (HEAD_PAN, ARMS, GRIPPER, WHEELS, LEGS, VIDEO, AUDIO_INPUT, AUDIO_OUTPUT) plus a free-form `custom: frozenset[str]` for robot-specific advertisements.
- **`hardware/controller.py::MotionTarget`** — generic head/body fields plus an `extras: dict[str, float]` for robot-specific joints (Reachy antennas, Atlas arm yaw, Spot foot pressure).

### The 3-step pattern

1. **Implement `RobotController`** in your own package (e.g. `pymaxim-atlas`):

   ```python
   # src/maxim_atlas/controller.py
   from maxim.hardware import RobotController, MotionTarget, PixelTarget, RobotCapabilities, MotionCapability, StreamCapability
   from maxim.hardware.controller import MotionOutcome

   class AtlasController(RobotController):
       @property
       def robot_type(self) -> str:
           return "atlas"

       def connect(self, timeout=30.0): ...
       def disconnect(self): ...
       # Motion and lifecycle methods return ``bool | MotionOutcome``: a MotionOutcome (truthy iff the move
       # completed, with a ``kind`` and ``reason`` when it did not) is preferred; a plain bool stays accepted in
       # 1.x. Callers read either through ``maxim.hardware.controller.as_outcome``, so never compare the result
       # with ``is True``.
       def goto_target(self, target: MotionTarget) -> bool | MotionOutcome:
           # Read generic head fields
           yaw = target.head_yaw or 0.0
           # Read robot-specific joints from extras
           left_arm = target.extras.get("left_arm_yaw", 0.0)
           gripper = target.extras.get("gripper_left", 0.0)
           return self._sdk.move(yaw=yaw, left_arm=left_arm, gripper=gripper, ...)
       def look_at_pixel(self, target: PixelTarget) -> bool | MotionOutcome: ...
       def get_current_pose(self) -> dict[str, float]: ...  # radians; "body_yaw" is required for body turns
       def wake_up(self) -> bool | MotionOutcome: ...
       def goto_sleep(self) -> bool | MotionOutcome: ...
       # ... see hardware/reachy/controller.py for the full list
   ```

   Two #1499 hooks, both optional (see [extension_api.md](extension_api.md) §1):
   - `read_body_yaw()` plans `turn_around`. Its default reads `get_current_pose()["body_yaw"]` and refuses the turn
     when that is missing or not finite, so a controller whose body turns must report `body_yaw`.
   - Call `mark_motion_accepted()` (from `maxim.hardware.controller`) just before the first actuator command in
     `goto_target` / `look_at_pixel`, and refuse without moving when it returns False:

   ```python
   if not mark_motion_accepted():
       return MotionOutcome.refused("cancelled", "cancelled before the move started")
   ```

2. **Register via the `maxim.robots` entry-point group** in your package's `pyproject.toml`:

   ```toml
   [project.entry-points."maxim.robots"]
   atlas = "maxim_atlas.controller:AtlasController"
   ```

   `RobotRegistry` auto-discovers it on next startup. No core code changes needed.

   **Reserved names (#1806 D18, owner 2026-11-30).** `reachy_mini` and `simulated` are built-in controller types, and built-ins always win: an entry point under either name is not loaded (one WARNING), and `RobotRegistry.register_controller_type` raises `BuiltinControllerTypeTaken` for any other class under it, so a plugin can never replace the Reachy controller and its motion-safety clamps. Register yours under its own name.

3. **(Optional) Ship a SEM template** so the agent has a body model:

   ```yaml
   # maxim_atlas/components/atlas.yaml
   component:
     name: atlas
     tags: [robot, body, embodied, humanoid]
     category: bodies

   entity:
     name: atlas
     entity_type: robot
     sensors:
       battery: {unit: ratio, range: [0, 1], initial: 1.0}
       left_arm_yaw: {unit: radians, range: [-3.14, 3.14], initial: 0.0}
       gripper_left: {unit: ratio, range: [0, 1], initial: 0.0}
       # ...
     modulators:
       motion:
         affordances:
           walk_to: {params: {x: float, y: float}, description: "Walk to a 2D coordinate"}
           grip: {params: {object: str, force: float}, description: "Close the left gripper"}
   ```

   Drop it in `~/.maxim/components/bodies/` (or ship it as part of your plugin) and the registry picks it up.

4. **(Optional) Ship robot-specific tools** in `maxim_atlas/tools.py`. Register them via `maxim.register_tool()` or your package's entry point.

That's it. The agent loop, default network, planning, and memory systems will use your robot through the `RobotController` interface and the SEM graph — no Maxim-side changes required.

### The Reachy Mini SEM template

As a reference, Maxim ships a SEM template for Reachy Mini at `bodies/reachy_mini` — an ode to the original embodiment that started this project. It models the robot's joints (head pose, body yaw, antennas), camera/microphone health, battery, motor temperature, and pose confidence as SEM sensors, with `look_at`, `nod`, `antenna_alert`, and lifecycle modulators. Use it as a reference when building a SEM template for your own robot:

```python
from maxim.embodiment.component_registry import ComponentRegistry

registry = ComponentRegistry()
reachy = registry.instantiate("bodies/reachy_mini", name="my_reachy")
print(reachy.sensors.keys())  # ['head_yaw', 'head_pitch', ..., 'antenna_left', ...]
```

### MotionTarget extras: how robot-specific joints work

`MotionTarget` keeps generic head/body fields on the dataclass, but pushes everything else into `extras: dict[str, float]`:

```python
from maxim.hardware import MotionTarget

# Reachy: antennas
target = MotionTarget(
    head_pitch=0.2,
    extras={"antenna_left": 0.5, "antenna_right": -0.5},
)

# Atlas: arms + grippers
target = MotionTarget(
    extras={
        "left_arm_yaw": 1.0,
        "left_arm_pitch": -0.3,
        "gripper_left": 0.7,
    },
)

# Spot: legs (each foot's pressure target)
target = MotionTarget(
    extras={
        "front_left_foot": 1.0,
        "front_right_foot": 1.0,
        "rear_left_foot": 0.8,
        "rear_right_foot": 0.8,
    },
)
```

A controller reads its own keys out of `extras` and ignores keys it doesn't recognize. This keeps the canonical motion command SDK-agnostic — the agent loop produces a single `MotionTarget`, every controller speaks its dialect through `extras`.

### What's still planned

The `selfy.py` mixin stack in `embodied_runtime/` is currently hardcoded for the Reachy SDK. Decomposing it into a `RobotController`-driven generic loop is a deferred item — no active plan doc; revive when a second robot target lands. When that lands, you'll be able to run the live media-capture loop against any registered robot, not just Reachy.

Until then, the recommended path for non-Reachy robots is:
- Use Maxim **headless** with your robot (the agent loop, planning, memory, and tools all work without `selfy.py`'s media loop)
- OR write a thin per-robot variant of the live loop that uses your SDK's capture API
