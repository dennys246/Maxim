- **Startup prepares only the large lane, and `--cloud-lane` accepts only `large`** (#1781): the large lane is the
  only one a model call uses, so the router build no longer checks, asks to download or downloads the medium and small
  lanes' models, or probes their remote URLs, on a leader, solo box or peer. `--cloud-lane medium|small` (and
  `MAXIM_CLOUD_LANE_MEDIUM_MODEL` / `_SMALL_MODEL`), which was accepted and never called, is now refused before the run
  starts (`CloudLaneUnserved`, exit 2); use `--cloud-lane large <model>` or `--cloud-fallback <model>`. The
  `lanes.medium` and `lanes.small` config entries stay valid. `maxim doctor` no longer counts a medium or small remote
  URL as a route to inference, and no longer fails on a medium or small loopback lane's key.
