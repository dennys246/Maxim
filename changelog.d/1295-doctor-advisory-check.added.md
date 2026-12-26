- **`maxim doctor` checks published security advisories against this install** (#1295 piece 1): a "Security
  advisories" row FAILs when the installed `pymaxim` is affected by one of the repository's published advisories,
  naming each one, its fixed version and the upgrade command for the install type. It makes one unauthenticated
  request to `api.github.com` (no version or host detail; the comparison is local) at most once per 24 h, cached in
  `util/advisory_cache.json` in the data home (default `~/.maxim`); a check is good only when every published
  advisory was judged and none affects the install. When it cannot check, the row is WARN while the last good check is under 7
  days old and FAIL after that or when there never was one. `maxim.diagnose()` and a run's start read the cache only
  and never fetch; a run's start logs one WARNING when the install is affected or unchecked for 7 days. Off switch:
  `maxim config set doctor.advisory_check false` (config format 1.8). `packaging` is now a core dependency.
