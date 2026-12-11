- **`--require-media`: a robot run that needs the camera refuses rather than run blind or headless** (#1806 PR 2b-i,
  experimental). With an explicit embodied `--mode`, and enforced in `exploration` and `live`, the run exits 2
  instead of going on without the robot's camera. The flag checks the camera only, not the microphone. It refuses:
  - a `media_backend: no_media`, configured, or forced by a proxy, a missing or unverified `wlan_ip`, or a tunnel.
    These are refused before any SDK session opens, so nothing is released;
  - a robot that does not connect, which previously fell back to headless;
  - a session that comes up without a camera, or a camera that gives no frame within 5 s.
- The flag is carried through every switch between embodied modes, and enforced again whenever the run returns to a
  perception mode.
  `maxim.devices.open_controller` takes `media_required=True` for the same guarantee. `RobotController.connect` gains
  a keyword-only `media_required`. A plugin controller whose `connect` does not declare it by name is refused when a
  run requires media, and connects as before otherwise.
