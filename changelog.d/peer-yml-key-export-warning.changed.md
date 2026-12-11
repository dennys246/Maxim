- When a router build falls back to the deprecated `peer.yml` for the large lane, it exports the leader key to
  `MAXIM_LANE_LARGE_REMOTE_API_KEY`, where child processes inherit it. Maxim now says so, with the fix.
  - **New warning:** `The leader key comes from the deprecated peer.yml and is exported to
    MAXIM_LANE_LARGE_REMOTE_API_KEY, which child processes inherit.` with a fix: `maxim peer connect <url>`, or, on a machine with a cloudflared config (likely a leader), deleting the
    stale peer.yml. It is
    logged once per process (a user warning in the display and a log line, event `peer_yml_key_export`, not a Python
    `warnings` warning), and it never includes the key.
