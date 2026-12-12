- **A leader now starts its own cloudflared tunnel when the machine runs cloudflared for other tunnels** (#1899).
  The auto-spawn skipped whenever any `cloudflared tunnel run` process existed, so a leader on a box serving other
  tunnels reported ready while its own tunnel answered HTTP 530.
  - Only a process that provably serves the tunnel in the leader's config counts: its tunnel UUID on the command
    line, or an absolute `--config` naming it. One that cannot be identified does not count, so the leader
    spawns. That covers a `--token` run, a run by tunnel name, and a bare `cloudflared tunnel run`, which is
    what the official Docker image runs with `TUNNEL_TOKEN`. At worst Cloudflare runs a second connector for
    the same tunnel.
  - `maxim tunnel start` no longer refuses, and `maxim tunnel status` no longer reports "running", because of
    another tunnel's cloudflared or service.
