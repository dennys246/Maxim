- **SCN-derived renders follow the perceived-time port** (world clock A-pre PR 3, D-WC2 revised). `StatisticianAgent`,
  `TemporalPatternsTool`, `TemporalReferenceSignal` and the simulation `Observer` take a keyword-only `port=` (default:
  the host's local calendar, so every output is unchanged). Under `NO_CALENDAR` no `[TEMPORAL]` line, rhythm or bin
  query, `current_phase` or relative date ("yesterday", "last Tuesday") is produced; the SCN's registration and NAc are
  untouched. `TemporalSignature.from_datetime` is new. No production caller passes a non-default port yet, so this is
  capability until OD-A10's embedded entry point supplies it.
