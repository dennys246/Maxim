- `maxim config set`/`get`/`list`, `maxim doctor` (and so `GET /api/diagnose`) and the loader's log lines no longer print two
  shapes of API key placed in `lanes.<tier>.remote_api_key_ref` or `MAXIM_LANE_<TIER>_REMOTE_API_KEY` (#1912, a
  follow-up to GHSA-rm3x-grr2-hfff):
  - a key starting with `/` or `~`, which counted as a file path. A path now prints only when its file exists; doctor's
    "file missing" row no longer shows the value or puts it in its fix command;
  - `keyring:<service>:<account>` with a key in either part. A keyring URI now prints only when both parts are
    non-empty and neither looks like a key.
- A `remote_api_key_ref` starting with `~` and a user name that does not exist no longer crashes `maxim doctor` or
  the key resolution.
- Smaller redaction fixes:
  - the router build's copy of a key file or keyring entry into `MAXIM_LANE_<TIER>_REMOTE_API_KEY` is marked as derived, so `config
    get` and doctor report the configured reference with source `config`, with no shadowing warning and no "inline key
    from env" row;
  - fields whose names end in `_key`, `password` or `credential` are redacted;
  - `PeerConfig.api_key`, `LLMConfig.api_key`, `LLMConfig.providers` and `ProviderPlacement.api_key` are left out of
    their reprs;
  - `maxim serve`'s hint names the console token's real file (`XDG_CONFIG_HOME` or `APPDATA` apply) and no longer
    says that `--show-token` needs a terminal;
  - every redacting site uses the one `<redacted>` marker;
  - `maxim tunnel key rotate` shows the new and old keys as their last 4 characters, like `maxim peer key set`. It
    showed the first and last 6, and a key of 13 characters or fewer whole.
