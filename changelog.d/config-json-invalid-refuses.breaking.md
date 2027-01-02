- A `config.json` that parses but fails validation (a value of the wrong type or out of range, an unknown or
  misspelled key) now stops every command with exit 2, naming the setting and the fix, instead of being silently
  replaced by the built-in defaults. Before, a run could start on settings you never chose, with no warning beyond
  a log line. A subcommand's own `-h` refuses too. A `config.json` with a newer major format stops the same way,
  naming the upgrade. Library calls that read config (`maxim.run`, `maxim.create.router()`, the other API verbs,
  `python -m maxim.models.download`) raise the same typed errors: `ConfigJsonInvalid`, `ConfigJsonTooNew` and
  `ConfigJsonUnreadable` (all three, with `ConfigDirUnreadable`, in `maxim.exceptions.CONFIG_JSON_UNLOADABLE`).
  - `maxim doctor`, `maxim.diagnose()` and `maxim config` still run against such a file: doctor reports it as a
    failed row, `config get`/`list` print the error with the fix instead of a traceback, and `config set`/`unset`
    refuse and name the fix. A top-level `maxim --help` still prints.
  - A file that is not JSON, whose top level is not an object (a bare `null`, a list, a number), has an integer too
    long to read or nests too deeply is reported as unreadable (`maxim` already refused to start on those), not read
    as no config.
  - A running leader proxy whose `config.json` is edited so it no longer loads refuses the next inference request
    (HTTP 503), and every one after, until the file loads again. A peer's request to it fails with that fix ("run
    `maxim doctor` on the leader"), not as a leader that is not responding, and the peer's readiness probe names it.
  - A refusal's message and fix are printed escaped and bounded (control characters shown escaped, at most 400
    characters each), in `maxim doctor` and after `maxim config edit` too, since a validation error can quote the
    file's keys and values. That includes the existing
    `profiles.yml` and `llm.json` refusals that stop `maxim`, which go through the same printer.
  - **Migration:** run `maxim doctor`. If it reports config.json, run `maxim config edit` and fix (or remove) the
    setting it names; runs start again once the file validates.
