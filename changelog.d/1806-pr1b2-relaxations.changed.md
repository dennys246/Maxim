- **A pinned robot keeps its camera when it can be shown to be the robot** (#1806 PR 1b-ii).
  - When the robot's `wlan_ip` differs from the address Maxim dialled (a wired link, Tailscale, a second interface)
    or the entry is a tunnel, Maxim checks the daemon at that `wlan_ip`: the same pinned `hardware_id` on the
    hardware backend keeps the camera. A `wlan_ip` that is a name, or that fails the check, runs that connect with
    `no_media`, as does a missing `wlan_ip`.
  - `NO_PROXY` is honoured for a pinned connect: it is refused only when the Reachy SDK's own WebSocket or
    `requests` client would route the robot connection through a proxy, and the refusal names the address to
    exempt. The camera still needs no proxy configured at all.
  - A media release left over from an earlier connect of the same controller is undone over REST
    (`POST /api/media/acquire`) before a connect that wants the camera; if that fails, the connect uses `no_media`.
  - Whenever a pinned connect falls back to `no_media`, it warns that this releases the robot's camera and
    microphone for every client of the robot until `POST /api/media/acquire`. `maxim doctor` warns ahead of time
    when a configured proxy will make a pinned robot's run use `no_media`.
- **A reconnect that would lose the camera ends the run** (#1806 PR 1b-ii, owner decisions D16, D16′): a pinned
  run whose camera is shown not to come from the robot any more (another robot or a simulator at its `wlan_ip`, no
  `wlan_ip`, a proxy configured, a re-acquire the robot refused) stops its motion and exits 2
  (`DeviceMediaUnavailable`) rather than continue blind; nothing is released on the robot by that refused
  reconnect. A network failure at `wlan_ip` during a reconnect is retried like any other dropped connection.
