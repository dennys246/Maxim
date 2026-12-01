- **A robots.yaml entry that pins `hardware_id:` connects only to the robot it pins** (#1806 PR 1b).
  - Before connecting, the daemon's `/api/daemon/status` must report that `hardware_id` and the hardware backend
    (`simulation_enabled` and `mockup_sim_enabled` both `false`). Right after the SDK connects, its own session must
    report the same; REST and the session reaching different daemons is a `DeviceIdentityDivergence`, and that
    daemon's camera is never re-acquired or released by the cleanup.
  - A refused pinned connect raises a typed `DeviceConnectRefused` (`DeviceUnreachable`, `DeviceConfigRefused`,
    `DeviceIdentityMismatch`, `DeviceIdentityUnreported`, `DeviceIdentityDivergence`, `DeviceIdentityUnverified`)
    and the robot run exits 2 with a fix hint. It never falls back to headless mode.
  - The SDK dials the address the probe verified, never a name it would resolve again. The camera rules and the
    proxy rules are in the #1806 PR 1b-ii entry.
  - A `localhost_only` entry counts as Maxim running on the robot only when the robot's own local hardware id
    equals the pin; otherwise it is treated as an SSH tunnel.
  - The registry connects a pinned entry only through a controller that verified the pin (`verified_identity()`),
    and never reuses an already-connected controller that did not. `maxim doctor` reports a pinned entry the run
    would refuse (another robot, a simulator, a proxy the SDK would use) as a failure.
  - A mid-run reconnect that finds a different robot, or is refused by a local setting, latches the stop, is never
    retried, and ends the run (exit 2). Only an unreachable robot is retried.
- **A `tunnel: true` entry dials its tunnel in `network` mode** (#1806 PR 1b), no longer `localhost_only`, whose
  `default`/`auto` media read this machine's camera and microphone as the robot's. An UNPINNED tunnel run uses
  `no_media` (no camera, no robot microphone; speech plays on this machine's speakers) and warns: the SSH tunnel
  carries only the control port. A pinned tunnel keeps its media when the robot's `wlan_ip` verifies (PR 1b-ii). A
  `ReachyMiniController` built directly is held to the networked-camera rule too. A tunnel is refused when
  `localhost:8000` is already in use before it starts, or when its ssh process has exited, so another listener is
  never taken for the robot.
