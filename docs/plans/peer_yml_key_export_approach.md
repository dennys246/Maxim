# The leader key in the process environment: approach note (1.3.6 redaction line, item 6)

Status: DECIDED 2026-12-05 (owner): option A now, built in the PR that adds this note; option B as its own PR, after
a design pass. Decisions 2 and 3 below stay open for B's design pass. Amended 2026-12-06 (owner, after the three-lens
review): A ships the warning WITHOUT the derived mark. `mark_env_derived` means "a copy of config.json's own setting";
marking peer.yml's key alone made `resolve_setting` report the URL from env and the key as unset, and dropped the key
from doctor's migration script, so an operator following it lost the key. The warning points at
`maxim peer connect <url>`: setting only the key ref leaves the lane URL unset, so the fallback (and the export) keeps
running. Follows GHSA-rm3x-grr2-hfff (published
2026-12-05), #1912 and its PR. Written 2026-12-05.

## The problem

A peer's leader key reaches `os.environ["MAXIM_LANE_<TIER>_REMOTE_API_KEY"]` from four writers:

| Writer | When | Marked derived (#1912 PR)? |
|---|---|---|
| `runtime/lane_backends.py::_project_lane_tier` | every router build, from `lanes.<tier>.remote_api_key_ref` (key file or keyring) | yes |
| `runtime/lane_backends.py::_project_peer_yml_fallback` (peer.yml fallback) | a router build with no config.json lane URL and a `peer.yml` | no (option A warns instead) |
| `peer/config.py::apply_peer_config_to_env` | no caller in `src/` today; a public function | no |
| `peer/cli.py::_run_peer_test` | `maxim peer connect` / `peer test` | no |

And these read the key back from the environment rather than from config:

- `peer/config.py::register_leader_endpoint._leader_auth`: the `auth_provider` of the `"leader"` HTTP endpoint (probes,
  doctor, the proxy and the peer CLI);
- `runtime/lane_models.py` (the lane's `remote_api_key`);
- `doctor/cli.py` (the default `--key` for `maxim peer test`/doctor's peer section);
- `config_loader.resolve_setting` (the env layer) and `decision_log._capture_env_snapshot` (redacted).

What the env placement costs, after the 1.3.5 and #1912 fixes:

1. **Every child process inherits the key.** `utils/child_env.py::child_env` copies `os.environ`, so a harness-spawned
   sim, a spawned `maxim`, and anything else Maxim launches gets the key. The model's host tools do NOT
   (`tools/base.py::host_tool_env` is an allowlist), so the model cannot read it through a tool.
2. **The key is not labelled correctly outside the writer's process.** The #1912 derived mark is process-local, so in a
   child, and for the three peer.yml-derived writers everywhere, doctor reports the key as "inline key from env (legacy)" and
   tells the operator to `unset` a variable they never exported. The value stays redacted.
3. **peer.yml is deprecated (compat read only) but silent.** Nothing tells the operator their key is being read from
   `peer.yml` and exported, or how to move it to a mode-0600 key file referenced from config.json.

No path leaks the key's value any more (the canary in `test_config_cli` covers every surface). This is about where
the key lives and what the operator is told, not a live leak.

## Why it needs an approach note

`_leader_auth` reads the env var at request time, so a key rotation (`maxim peer key set`) bites immediately. Taking
the key out of the environment means giving `_leader_auth` and `lane_models` another source, which changes the
key-rotation and process-boundary contracts. Every input this design consults could lie:

- **the env var**: an operator export (must keep winning; documented precedence), or one of our own writes;
- **config.json's ref**: may point at a file that changes (rotation) or a keyring entry that is locked;
- **peer.yml**: deprecated, may disagree with config.json;
- **the process boundary**: a child cannot tell our write from an operator export.

## Options

**A. Warning only (smallest; about 20 `src/` lines).** One WARNING per process when the peer.yml fallback exports a
key: "the leader key comes from the deprecated peer.yml and is exported to MAXIM_LANE_LARGE_REMOTE_API_KEY; move it
to a key file: `maxim config set lanes.large.remote_api_key_ref <file>`". Also mark that write derived, so doctor
stops calling it an operator export in this process. Nothing else changes. It leaves cost 1 as it is.

**B. Process-local key holder (recommended; about 120–180 `src/` lines, design pass first).** Writers put the
resolved key in a process-local holder keyed by tier (`lane_backends`), not in `os.environ`. `_leader_auth`,
`lane_models` and doctor's default key read the holder first, then an operator's env export. A child process that
needs the key gets the REFERENCE (`lanes.<tier>.remote_api_key_ref`), never the bytes. Rotation keeps working because
the holder re-resolves the ref on a config generation change (#1411's mechanism). Fixes costs 1 and 2, and with A's
warning, cost 3. Risk: every harness that relied on a child inheriting the key must pass the ref instead (the Roy
runner and the sim harnesses: the wire map is part of the design pass).

**C. Scrub at the boundary.** `child_env` drops `MAXIM_LANE_*_REMOTE_API_KEY` unless the caller opts in. That is
smaller than B but a band-aid: the key still lives in the environment, and an opt-in list is one more allowance
someone forgets.

## Decisions owed (asked together)

1. A now and B as its own PR, or A alone? (Recommendation: A in 1.3.6, B planned as its own PR with a design pass.)
2. B's child contract: children get the ref, never the bytes. Accepted?
3. Should `apply_peer_config_to_env` (no caller in `src/`) be deprecated with a DeprecationWarning? If so, the 1.3.6
   release notes name it (Overdrive's warnings-as-errors ask, M105 in the 1.3.6 release plan, PR #1915).

Regression guard for whichever ships: the canary `tests/unit/test_config_cli.py::test_a_planted_key_reaches_no_surface`
plus a new peer.yml-planting case, and (B) a child-process test that the key bytes are absent from the child's
environment.
