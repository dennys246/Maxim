- A `config.json` that parses but fails validation (a value of the wrong type or out of range, an unknown or
  misspelled key) now stops every command with exit 2, naming the setting and the fix, instead of being silently
  replaced by the built-in defaults. Before, a run could start on settings you never chose, with no warning beyond
  a log line. A `config.json` with a newer major format stops the same way, naming the upgrade (or
  `maxim config downgrade`). Library calls (`maxim.run`, `maxim.create.router()` and the other API verbs) raise the
  same typed errors, `ConfigJsonInvalid` and `ConfigJsonTooNew`.
  - `maxim doctor` and `maxim config` still run against such a file: `doctor` reports it, `config get`/`list`
    print the error with the fix instead of a traceback, and `config set`/`unset` refuse and name the fix.
  - A file that is not JSON, holds a bare `null`, or has an integer too long to read is reported as unreadable
    (`maxim` already refused to start on those), not read as no config.
  - **Migration:** run `maxim doctor`. If it reports config.json, run `maxim config edit` and fix (or remove) the
    setting it names; runs start again once the file validates.
