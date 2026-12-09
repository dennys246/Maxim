- A peer whose first run migrated `peer.yml` into `config.json` (config.json absent, peer.yml present, no
  cloudflared config) hung forever at its first config read: the migration's write cleared the config cache while
  the read still held its lock. The lock is re-entrant now.
