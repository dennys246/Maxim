- **Startup prepares only the large lane, and `--cloud-lane` accepts only `large`** (#1781): the large lane is the
  only one a model call uses, so the router build no longer checks, asks to download or downloads the medium and small
  lanes' models, or probes their remote URLs, on a leader, solo box or peer.
  - **What breaks:** `--cloud-lane medium|small` was accepted and never called; it now refuses the run before it
    starts (`CloudLaneUnserved`, exit 2). So does a stale exported `MAXIM_CLOUD_LANE_MEDIUM_MODEL` /
    `MAXIM_CLOUD_LANE_SMALL_MODEL`, at the router build. Migrate with `--cloud-lane large <model>` (or
    `--llm <cloud-model>`), or `--cloud-fallback <model>`, and unset the old variables.
  - **On a GPU-less box** (no large lane) the medium lane's download no longer stands in for the model calls: the run's
    fallback router asks for its own model, once, at the same terminal prompt. `maxim.run` / `maxim.create.router()`
    there no longer download a model before refusing.
  - The `lanes.medium` and `lanes.small` config entries stay valid. A cloud placement or cloud URL on them is still
    accepted but never called: it no longer takes a `MAXIM_MAX_CLOUD_LANES` slot or counts as cloud billing, and
    `maxim doctor` warns about it. Doctor no longer counts a medium or small lane as a route to inference, names the
    fallback router's model when there is no large lane, and no longer offers to download a medium model nothing
    loads. The startup banner marks the unused lanes.
