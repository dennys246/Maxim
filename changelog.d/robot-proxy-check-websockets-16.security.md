- **The robot connection's proxy check works with `websockets` 16 and later**: `websockets` 16.0 moved its proxy
  resolver from `websockets.uri` to `websockets.proxy`, and the check took the missing resolver to mean a
  `websockets` older than 15, which never uses a proxy. On an install where `websockets` 16 or later sits beside the
  robot SDK (the SDK's own requirement stops below 16, so this takes an override or a later SDK), a robot connection
  that a proxy setting (`socks_proxy`, for example) sent through a proxy could pass as direct. The check now picks
  the resolver by the imported `websockets` version and refuses the connection when the version does not parse or
  its resolver is not where that version keeps it. The `websockets` tests no longer need `requests`, so they cannot
  skip for it; the CI unit lane now installs `requests` (a workflow test pins that), so the test of its own resolver
  runs too.
