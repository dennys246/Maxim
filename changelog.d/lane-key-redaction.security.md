- **A lane API key is no longer written to the log or printed**: `resolve_setting`'s "config
  override" warning printed a secret setting's value whenever its env layer held the key and config.json held a
  reference. pymaxim creates that shape itself on every host that uses a key reference:
  - the router build reads the key file (or keyring entry) named by `lanes.<tier>.remote_api_key_ref` into
    `MAXIM_LANE_<TIER>_REMOTE_API_KEY`;
  - `peer.yml`'s key is exported there too.

  Every later resolve, including each `GET /api/diagnose` the Console makes, logged the key. On a device that log is
  the system journal. Inline key material in a secret field now prints as `<redacted>` everywhere through one rule
  (`config_loader.printable_setting`): both of `resolve_setting`'s log lines, doctor's rows, `maxim config get` and
  `config list` (`--json` too).
  - The errors for a key written inline in config.json, or pasted after `keyring:`, no longer quote it (doctor shows
    them in the rows `/api/diagnose` returns).
  - A value counts as a keyring reference only in the `keyring:<service>:<account>` form.
  - `maxim peer connect` and `peer key set` show only the key's last 4 characters (a key shorter than 12, none). They
    used to show its first and last 6, and the whole key if it had 13 characters or fewer.
  - `maxim serve` prints the console token in its startup banner only to a terminal. A redirected stdout (a log, the
    Reachy app runner's journal) gets where to read it: `maxim serve --show-token`, or
    `~/.config/maxim/console_token`. `--show-token` and `device_console_handoff` still return it.

  **Rotate the leader key** on any host that ran pymaxim 1.3.4 or earlier with `lanes.<tier>.remote_url` and
  `remote_api_key_ref` set (the recommended setup), with `peer.yml`, or with a key written inline in config.json:
  its logs, and doctor output it served, may hold the key. Rotate the console token (`maxim serve --rotate-token`)
  where `maxim serve` ran with stdout redirected to a log.
